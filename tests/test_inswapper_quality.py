"""inswapper_128 quality: 256-px boost, paste mask, colour match, several source photos."""

import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from insightface.app.common import Face  # noqa: E402
from insightface.utils import face_align  # noqa: E402

import modules.face_analyser as face_analyser  # noqa: E402
import modules.globals  # noqa: E402
import modules.processors.frame.face_swapper as face_swapper  # noqa: E402


def _kps(scale: float) -> np.ndarray:
    """Key points of a face drawn ``scale`` times larger than the 128-px crop."""
    return np.float32((face_align.arcface_dst + [8, 0]) * scale + 20)


class BoostTest(unittest.TestCase):
    def test_tiles_are_put_back_where_they_came_from(self):
        aimg = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        handed = []

        def echo(_swapper, _source, tile):
            handed.append(tile)
            return tile

        with patch.object(face_swapper, "_swap_aligned_face", echo):
            out = face_swapper._swap_tiles(None, None, aimg, 2)
        np.testing.assert_array_equal(out, aimg)
        np.testing.assert_array_equal(handed[1], aimg[0::2, 1::2])  # each pass sees one sub-grid

    def boost(self, scale, pass_ms=30.0, live=False, setting=""):
        swapper = SimpleNamespace(input_size=(128, 128), session=None, dlc_pass_ms=pass_ms)
        face_swapper.LIVE_THREAD.on = live
        self.addCleanup(vars(face_swapper.LIVE_THREAD).clear)
        with patch.object(face_swapper, "SWAP_BOOST", setting):
            return face_swapper._boost(swapper, _kps(scale))

    def test_when_the_face_is_drawn_at_256(self):
        self.assertEqual(self.boost(1.0), 1)                         # 128 px in the frame: no gain
        self.assertEqual(self.boost(2.0), 2)                         # photo or video on a GPU
        self.assertEqual(self.boost(2.0, pass_ms=750.0), 1)          # on a CPU: 4x too slow
        self.assertEqual(self.boost(2.0, live=True), 1)              # Live on an M2 Max (30 ms)
        self.assertEqual(self.boost(2.0, pass_ms=2.5, live=True), 2) # Live on a fast NVIDIA card
        self.assertEqual(self.boost(2.0, setting="0"), 1)
        self.assertEqual(self.boost(2.0, pass_ms=750.0, setting="1"), 2)
        self.assertEqual(face_swapper._boost(face_swapper._Swapper256("hyperswap_1a_256", None), _kps(2.0)), 1)

    def test_live_on_another_thread_leaves_renders_alone(self):
        swapper = SimpleNamespace(input_size=(128, 128), session=None, dlc_pass_ms=30.0)
        in_live = []

        def live():
            face_swapper.LIVE_THREAD.on = True
            in_live.append(face_swapper._boost(swapper, _kps(2.0)))

        with patch.object(face_swapper, "SWAP_BOOST", ""):
            thread = threading.Thread(target=live)
            thread.start()
            thread.join()
            self.assertEqual(in_live, [1])                                # Live on an M2 Max: 128 px
            self.assertEqual(face_swapper._boost(swapper, _kps(2.0)), 2)  # a render meanwhile: 256

    def test_inswapper_is_timed_once_at_load(self):
        def inswapper(provider):
            return SimpleNamespace(session=SimpleNamespace(get_providers=lambda: [provider, "CPUExecutionProvider"]))

        def fail(_session):
            raise RuntimeError("no dummy run here")

        gpu, cpu, odd = inswapper("CoreMLExecutionProvider"), inswapper("CPUExecutionProvider"), inswapper("X")
        with patch.object(face_swapper, "SWAP_BOOST", ""):
            with patch.object(face_swapper, "_session_pass_ms", lambda _session: 30.4):
                self.assertEqual(face_swapper._inswapper_note(gpu),
                                 "Face swap model: inswapper_128 on CoreMLExecutionProvider (30 ms per pass).")
            with patch.object(face_swapper, "_session_pass_ms", side_effect=AssertionError("timed a CPU")):
                self.assertEqual(face_swapper._inswapper_note(cpu), "Face swap model: inswapper_128 on CPUExecutionProvider.")
            with patch.object(face_swapper, "_session_pass_ms", fail):
                self.assertIn("(not timed, so faces stay at 128 px: no dummy run here).", face_swapper._inswapper_note(odd))
        self.assertEqual(gpu.dlc_pass_ms, 30.4)
        self.assertFalse(hasattr(cpu, "dlc_pass_ms") or hasattr(odd, "dlc_pass_ms"))  # so: no boost


class PasteMaskTest(unittest.TestCase):
    def test_full_below_the_eyes_rounded_on_top(self):
        oval = face_swapper._get_soft_alpha(128)
        masked = face_swapper._masked_alpha(128)
        self.assertLess(int(masked[8, 8]), 30)                   # top corner: still out
        self.assertGreater(int(masked[110, 16]), 200)            # jaw corner: swapped now,
        self.assertLess(int(oval[110, 16]), 100)                 # where the oval left it
        self.assertLessEqual(int(masked[127, 64]), 4)            # a feathered border all round
        self.assertFalse(masked.flags.writeable or oval.flags.writeable)  # shared templates
        face_swapper._get_soft_alpha(256)                    # one per size: 128 and 256 mix in a video
        self.assertIs(face_swapper._get_soft_alpha(128), oval)
        big = cv2.resize(face_swapper._masked_alpha(256), (128, 128), interpolation=cv2.INTER_AREA)
        self.assertLessEqual(int(np.abs(big.astype(int) - masked.astype(int)).max()), 24)

    def test_colour_match_takes_the_frames_colour_under_the_face(self):
        original = np.full((128, 128, 3), (90, 120, 160), dtype=np.uint8)
        fake = np.full((128, 128, 3), (60, 140, 210), dtype=np.uint8)   # an orange cast
        fake[40:60, 40:90] = (20, 20, 20)                               # dark eyes and brows
        alpha = np.zeros((128, 128), dtype=np.uint8)
        alpha[20:110, 20:110] = 255
        out = face_swapper._match_colour(fake, original, alpha)
        self.assertLessEqual(int(np.abs(out[100, 30].astype(int) - original[100, 30]).max()), 3)
        self.assertLess(int(out[50, 60].max()), 80)                     # detail kept, only shifted
        alpha[:] = 0                                                    # face all covered
        self.assertIs(face_swapper._match_colour(fake, original, alpha), fake)

    def test_colour_match_ignores_the_part_past_the_frame(self):
        # The crop's left 70 px lie left of the frame: the model was given black
        # there and painted black, which pulled the whole face brighter.
        frame = np.full((200, 200, 3), (90, 120, 160), dtype=np.uint8)
        fake = np.full((128, 128, 3), (60, 140, 210), dtype=np.uint8)
        fake[:, :70] = 0
        M = np.float32([[1, 0, 70], [0, 1, 0]])
        with patch.object(face_swapper, "COLOR_MATCH", True), patch.object(face_swapper, "SWAP_SHARPEN", 0.0), \
             patch.object(modules.globals, "occlusion_mask", False):
            out = face_swapper._fast_paste_back(frame.copy(), fake, fake, M)
        self.assertLessEqual(int(np.abs(out[64, 10].astype(int) - frame[64, 10]).max()), 3)


class SourcePhotosTest(unittest.TestCase):
    def setUp(self):
        face_analyser._source_face.cache_clear()
        self.addCleanup(face_analyser._source_face.cache_clear)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.paths = []
        for name in ("front.jpg", "left.jpg", "stranger.jpg"):
            path = os.path.join(self.folder.name, name)
            open(path, "wb").close()
            self.paths.append(path)

    def face(self, *direction):
        embedding = np.zeros(512, dtype=np.float32)
        embedding[:len(direction)] = direction
        return Face(bbox=np.zeros(4), kps=np.zeros((5, 2)), embedding=embedding * 20.0)

    def source_face(self, paths, main=None):
        front, left = self.face(1.0, 0.0), self.face(0.6, 0.8)
        stranger, someone = self.face(0.0, 0.0, 1.0), self.face(0.0, 0.0, 0.0, 1.0)
        found = {"front.jpg": [front], "left.jpg": [stranger, left], "stranger.jpg": [someone]}
        said = []
        with patch.object(modules.globals, "source_paths", paths), \
             patch.object(face_analyser, "imread_unicode", lambda p: os.path.basename(p) if os.path.exists(p) else None), \
             patch.object(face_analyser, "get_one_face", lambda f: found[f][0]), \
             patch.object(face_analyser, "get_many_faces", lambda f: found[f]), \
             patch("modules.core.update_status", lambda text, *_: said.append(text)):
            return face_analyser.get_source_face(main or self.paths[0]), said

    def test_one_photo(self):
        face, said = self.source_face([])
        np.testing.assert_allclose(face.normed_embedding[:2], [1.0, 0.0], atol=1e-6)
        self.assertEqual(said, [])

    def test_photos_of_the_person_are_averaged_and_others_left_out(self):
        face, said = self.source_face(self.paths + [os.path.join(self.folder.name, "lfet.jpg")])
        expected = np.float32([1.6, 0.8]) / np.linalg.norm([1.6, 0.8])  # front + the matching face in left.jpg
        np.testing.assert_allclose(face.normed_embedding[:2], expected, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(face.embedding)), 20.0, places=3)
        self.assertEqual(said, ["Source face: the average of 2 photos; left out, no face like "
                                "the first photo's: stranger.jpg; could not read: lfet.jpg."])

    def test_extra_photos_of_an_older_pick_are_ignored(self):
        face, _ = self.source_face(self.paths[1:], main=self.paths[0])  # source_path set alone since
        np.testing.assert_allclose(face.normed_embedding[:2], [1.0, 0.0], atol=1e-6)

    def test_a_failed_read_and_a_new_det_size_are_tried_again(self):
        front = self.face(1.0, 0.0)
        reads = [None]  # the first read fails: the photo is still being written

        def read(path):
            return reads.pop() if reads else os.path.basename(path)

        with patch.object(modules.globals, "source_paths", []), \
             patch.object(face_analyser, "imread_unicode", read), \
             patch.object(face_analyser, "get_one_face",
                          lambda _frame: front if modules.globals.det_size == 640 else None):  # too small at 160
            with patch.object(modules.globals, "det_size", 160):
                self.assertIsNone(face_analyser.get_source_face(self.paths[0]))  # unreadable
                self.assertIsNone(face_analyser.get_source_face(self.paths[0]))  # read; no face at 160
            with patch.object(modules.globals, "det_size", 640):
                self.assertIs(face_analyser.get_source_face(self.paths[0]), front)

    def test_a_missing_photo(self):
        face, _ = self.source_face([], main=os.path.join(self.folder.name, "gone.jpg"))
        self.assertIsNone(face)


if __name__ == "__main__":
    unittest.main()
