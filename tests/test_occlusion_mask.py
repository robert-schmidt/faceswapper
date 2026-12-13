"""Tests for the occlusion mask: the CoreML graph rewrite it relies on, the
paste-back gating, and the live preview holding the face through a detector
miss. No real model is loaded.
"""
import hashlib
import os
import queue
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import modules.globals  # noqa: E402
import modules.processors.frame.face_enhancer as face_enhancer  # noqa: E402
import modules.processors.frame.face_swapper as face_swapper  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules.onnx_optimize import _decompose_asymmetric_conv_transpose  # noqa: E402


class ConvTransposeRewriteTest(unittest.TestCase):
    def test_rewrite_is_exact(self):
        """Unpadded ConvTranspose + Slice equals the asymmetric-pad original."""
        rng = np.random.default_rng(0)
        weight = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
        node = helper.make_node(
            "ConvTranspose", ["x", "w"], ["y"],
            kernel_shape=[3, 3], strides=[2, 2], pads=[0, 0, 1, 1],
        )
        graph = helper.make_graph(
            [node], "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 16, 16])],
            [numpy_helper.from_array(weight, "w")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
        model.ir_version = 8
        x = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)

        def run(m):
            session = onnxruntime.InferenceSession(
                m.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            return session.run(None, {"x": x})[0]

        expected = run(model)
        self.assertTrue(_decompose_asymmetric_conv_transpose(model))
        onnx.checker.check_model(model)
        self.assertEqual([n.op_type for n in model.graph.node], ["ConvTranspose", "Slice"])
        np.testing.assert_array_equal(run(model), expected)
        # Nothing left to rewrite the second time.
        self.assertFalse(_decompose_asymmetric_conv_transpose(model))


class PasteBackOcclusionTest(unittest.TestCase):
    def test_occluded_pixels_keep_the_original_frame(self):
        """Where the occlusion mask is 0 the swap is not pasted."""
        frame = np.full((200, 200, 3), 10, dtype=np.uint8)
        fake = np.full((128, 128, 3), 250, dtype=np.uint8)
        # Aligned crop = frame[36:164, 36:164], unscaled.
        M = np.float64([[1, 0, -36], [0, 1, -36]])
        mask = np.full((128, 128), 255, dtype=np.uint8)
        mask[:, :64] = 0  # left half of the face is covered

        with patch.object(modules.globals, "occlusion_mask", True), \
             patch.object(face_swapper, "COLOR_MATCH", False), \
             patch.object(face_swapper, "occlusion_alpha", lambda *_: mask):
            out = face_swapper._fast_paste_back(frame.copy(), fake, fake, M)
        with patch.object(modules.globals, "occlusion_mask", False), \
             patch.object(face_swapper, "COLOR_MATCH", False):
            plain = face_swapper._fast_paste_back(frame.copy(), fake, fake, M)

        self.assertTrue((out[40:160, 40:95] == 10).all())    # covered: untouched
        self.assertGreater(int(out[100, 120, 0]), 200)        # visible: swapped
        self.assertGreater(int(plain[100, 80, 0]), 200)       # mask off: swapped


class MaskRunsBesideTheSwapTest(unittest.TestCase):
    def test_swap_face_starts_the_mask_before_the_swap_model_returns(self):
        from insightface.utils import face_align

        mask = np.full((128, 128), 255, dtype=np.uint8)
        mask[:, :64] = 0  # left half of the face is covered
        started, threads, seen, handed = threading.Event(), [], [], []

        def alpha(*args):
            handed.append(args)
            threads.append(threading.current_thread().name)
            started.set()
            return mask

        class _Swapper:
            input_size = (128, 128)

            def get(self, _frame, target, _source, paste_back=False):
                seen.append(started.wait(5))  # the mask is already under way
                return np.full((128, 128, 3), 250, dtype=np.uint8), face_align.estimate_norm(target.kps, 128)

        # Key points that put the aligned crop at frame[36:164, 36:164].
        target = SimpleNamespace(kps=np.float32(face_align.arcface_dst + [8 + 36, 36]))
        source = SimpleNamespace(normed_embedding=np.ones(512, dtype=np.float32))
        frame = np.full((200, 200, 3), 10, dtype=np.uint8)

        def swap(providers):
            started.clear()
            del threads[:], seen[:], handed[:]
            with patch.object(modules.globals, "occlusion_mask", True), \
                 patch.object(modules.globals, "execution_providers", providers), \
                 patch.object(modules.globals, "opacity", 1.0), \
                 patch.object(modules.globals, "mouth_mask", False), \
                 patch.object(modules.globals, "poisson_blend", False), \
                 patch.object(face_swapper, "_OCCLUDERS", [object()]), \
                 patch.object(face_swapper, "_HAS_TORCH_CUDA", False), \
                 patch.object(face_swapper, "COLOR_MATCH", False), \
                 patch.object(face_swapper, "get_face_swapper", lambda: _Swapper()), \
                 patch.object(face_swapper, "occlusion_alpha", alpha):
                return face_swapper.swap_face(source, target, frame)

        out = swap(["CPUExecutionProvider"])
        self.assertEqual(seen, [True])
        self.assertEqual(len(threads), 1)                      # once: not again at paste time
        self.assertTrue(threads[0].startswith("occluder"))
        self.assertIs(handed[0][0], frame)                     # the frame being swapped,
        np.testing.assert_array_equal(handed[0][1], face_align.estimate_norm(target.kps, 128))
        self.assertEqual(handed[0][2], 128)                    # on the swap model's own alignment
        self.assertTrue((out[40:160, 40:95] == 10).all())      # covered: untouched
        self.assertGreater(int(out[100, 120, 0]), 200)         # visible: swapped

        # Not run on an NVIDIA card yet: there the mask stays where it was, after the swap.
        with patch.object(started, "wait", lambda _timeout: started.is_set()):
            out = swap(["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(seen, [False])
        self.assertEqual(len(threads), 1)
        self.assertFalse(threads[0].startswith("occluder"))
        self.assertTrue((out[40:160, 40:95] == 10).all())


class SwapSharpenTest(unittest.TestCase):
    def test_a_soft_edge_in_the_swapped_face_is_pasted_crisper(self):
        frame = np.full((200, 200, 3), 10, dtype=np.uint8)
        fake = np.full((128, 128, 3), 60, dtype=np.uint8)
        fake[:, 64:] = 200
        fake = cv2.GaussianBlur(fake, (0, 0), 2.0)        # a soft vertical edge, like an eyelid
        M = np.float64([[1, 0, -36], [0, 1, -36]])        # aligned crop = frame[36:164, 36:164]

        def steepest_step(strength):
            with patch.object(modules.globals, "occlusion_mask", False), \
                 patch.object(face_swapper, "COLOR_MATCH", False), \
                 patch.object(face_swapper, "SWAP_SHARPEN", strength):
                out = face_swapper._fast_paste_back(frame.copy(), fake, fake, M)
            row = out[100, 70:130, 0].astype(int)
            return int(np.abs(np.diff(row)).max())

        self.assertGreater(steepest_step(1.0), steepest_step(0.0))


class BackendReportTest(unittest.TestCase):
    def _status_after_load(self, asked, running):
        said = []
        swapper = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: running))
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(face_swapper, "models_dir", folder), \
             patch.object(face_swapper, "FACE_SWAPPER", None), \
             patch.object(face_swapper, "IS_APPLE_SILICON", False), \
             patch.object(face_swapper, "_HAS_TORCH_CUDA", False), \
             patch.object(modules.globals, "execution_providers", asked), \
             patch.object(face_swapper.insightface.model_zoo, "get_model", lambda *_a, **_kw: swapper), \
             patch.object(face_swapper, "update_status", lambda text, *_: said.append(text)):
            open(os.path.join(folder, "inswapper_128.onnx"), "wb").close()
            self.assertIs(face_swapper.get_face_swapper(), swapper)
        return said[-2]  # the last line names the swap model

    def test_a_backend_that_did_not_start_is_reported(self):
        text = self._status_after_load(["CUDAExecutionProvider"], ["CPUExecutionProvider"])
        self.assertIn("CUDAExecutionProvider did not start", text)
        self.assertIn("CPU", text)

    def test_a_backend_that_started_is_named(self):
        text = self._status_after_load(["CUDAExecutionProvider"], ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertIn("loaded successfully (CUDAExecutionProvider)", text)

    def test_another_graphics_backend_taking_over_is_not_called_the_cpu(self):
        text = self._status_after_load(["TensorrtExecutionProvider", "CUDAExecutionProvider"],
                                       ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertIn("loaded successfully (CUDAExecutionProvider)", text)

    def test_asking_for_the_cpu_is_not_a_warning(self):
        text = self._status_after_load(["CPUExecutionProvider"], ["CPUExecutionProvider"])
        self.assertIn("loaded successfully (CPUExecutionProvider)", text)


class OccluderFingerprintTest(unittest.TestCase):
    def test_a_model_with_the_wrong_content_is_never_loaded(self):
        sessions = []
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(face_swapper, "models_dir", folder), \
             patch.dict(face_swapper.OCCLUDER_SHA256, {"xseg_2": hashlib.sha256(b"good").hexdigest()}), \
             patch("modules.onnx_optimize.optimize_for_coreml", lambda path, **_kw: path), \
             patch("modules.processors.frame._onnx_enhancer.build_provider_config", lambda: []), \
             patch.object(onnxruntime, "InferenceSession", lambda path, **_kw: sessions.append(path) or path):
            target = os.path.join(folder, "xseg_2.onnx")
            with open(target, "wb") as handle:
                handle.write(b"evil")
            with self.assertRaises(ValueError):
                face_swapper._load_occluder("xseg_2")
            self.assertEqual(sessions, [])            # not even opened as a model
            self.assertTrue(os.path.exists(target))   # and not deleted: it may be the user's file
            with open(target, "wb") as handle:
                handle.write(b"good")
            self.assertEqual(face_swapper._load_occluder("xseg_2"), target)

    def test_the_pinned_fingerprints_cover_every_model_that_can_be_chosen(self):
        self.assertEqual(set(face_swapper.OCCLUDER_SHA256), set(face_swapper.OCCLUDER_URLS))


class EnhancerOcclusionTest(unittest.TestCase):
    def test_gfpgan_paste_leaves_occluded_pixels_alone(self):
        frame = np.full((200, 200, 3), 10, dtype=np.uint8)
        enhanced = np.full((128, 128, 3), 250, dtype=np.uint8)
        M = np.float64([[1, 0, -36], [0, 1, -36]])  # crop = frame[36:164, 36:164]
        mask = np.full((128, 128), 255, dtype=np.uint8)
        mask[:, :64] = 0  # left half of the face is covered

        with patch.object(modules.globals, "occlusion_mask", True), \
             patch.object(face_swapper, "occlusion_alpha", lambda *_: mask):
            face_enhancer._paste_back(frame, enhanced, M, output_size=128)

        self.assertTrue((frame[40:160, 40:95] == 10).all())   # covered: untouched
        self.assertGreater(int(frame[100, 130, 0]), 200)       # visible: enhanced


class OcclusionAlphaTest(unittest.TestCase):
    def test_thin_occluder_keeps_the_face_next_to_it(self):
        """Tight feather beside a finger and along the face contour."""
        model_mask = np.zeros((256, 256), dtype=np.float32)
        model_mask[40:216, 40:216] = 1.0   # face: 20..108 at 128px
        model_mask[:, 120:136] = 0.0       # finger across it: columns 60..68

        class _Session:
            def get_inputs(self):
                return [type("Input", (), {"name": "input"})()]

            def run(self, _outputs, _feed):
                return [model_mask[np.newaxis, :, :, np.newaxis]]

        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        M = np.float64([[1, 0, 0], [0, 1, 0]])
        with patch.object(face_swapper, "get_occluders", lambda: [_Session()]):
            alpha = face_swapper.occlusion_alpha(frame, M, 128)
            big = face_swapper.occlusion_alpha(frame, M * 4, 512)

        self.assertTrue((alpha[30:98, 60:68] == 0).all())   # finger: original
        self.assertGreater(int(alpha[64, 54]), 200)          # 6px beside it: swapped
        self.assertLess(int(alpha[64, 20]), 128)             # at the contour: fading,
        self.assertGreater(int(alpha[64, 24]), 200)          # 4px inside it: swapped
        self.assertEqual(big.shape, (512, 512))              # enhancer-sized crop
        self.assertTrue((big[130:380, 244:268] == 0).all())

    def _alpha(self, model_mask):
        class _Session:
            def get_inputs(self):
                return [type("Input", (), {"name": "input"})()]

            def run(self, _outputs, _feed):
                return [model_mask[np.newaxis, :, :, np.newaxis]]

        with patch.object(face_swapper, "get_occluders", lambda: [_Session()]):
            return face_swapper.occlusion_alpha(np.zeros((128, 128, 3), np.uint8), np.float64([[1, 0, 0], [0, 1, 0]]), 128)

    def test_a_small_hole_inside_the_face_is_closed_and_a_large_one_is_kept(self):
        """A mark on the forehead the model is unsure about must not show as a blotch
        of the person's own skin; a cup in front of the mouth must stay."""
        model_mask = np.zeros((256, 256), dtype=np.float32)
        model_mask[40:216, 40:216] = 1.0    # face: 20..108 at 128px
        model_mask[60:72, 150:166] = 0.3    # a mark: 6 x 8 px at 128px, touching nothing outside
        model_mask = cv2.GaussianBlur(model_mask, (0, 0), 1.5)  # soft, as the model draws it: a dip around the mark
        model_mask[150:200, 100:160] = 0.0  # a cup: 25 x 30 px

        alpha = self._alpha(model_mask)

        self.assertGreater(int(alpha[28:39, 72:86].min()), 250)  # the mark and around it: swapped
        self.assertTrue((alpha[75:100, 50:80] == 0).all())   # the cup: original

    def test_a_model_value_a_hair_under_zero_stays_original(self):
        """Rounded to -1 and stored as 8 bits it would be 255: the new face over everything outside the face."""
        model_mask = np.full((256, 256), -0.003, dtype=np.float32)
        model_mask[40:216, 40:216] = 1.0

        alpha = self._alpha(model_mask)

        self.assertEqual(int(alpha[:15].max()), 0)
        self.assertGreater(int(alpha[64, 64]), 250)

    def test_an_island_near_the_size_limit_is_closed_in_part(self):
        """Cut off at one size, an island that size was swapped in one frame and
        the person's own skin in the next."""
        def middle_of_an_island(side):  # a square island of this many px (128-px crop) on the cheek
            model_mask = np.zeros((256, 256), dtype=np.float32)
            model_mask[40:216, 40:216] = 1.0
            model_mask[130:130 + side * 2, 150:150 + side * 2] = 0.0
            return int(self._alpha(model_mask)[65 + side // 2, 75 + side // 2])

        limit = face_swapper.OCCLUDER_HOLE_MAX * 128 * 128  # 98 px
        self.assertTrue(9 * 9 < limit < 10 * 10 < 11 * 11 < 2 * limit < 15 * 15)
        closed, nearly, half, kept = (middle_of_an_island(side) for side in (9, 10, 11, 15))
        self.assertGreater(closed, 250)
        self.assertGreater(nearly, 200)        # just over the limit: not suddenly open
        self.assertTrue(40 < half < nearly)
        self.assertEqual(kept, 0)

    def test_the_face_is_swapped_right_up_to_a_hand_across_its_middle(self):
        """A hand under the eyes: the eyes just above it keep the new face."""
        model_mask = np.zeros((256, 256), dtype=np.float32)
        model_mask[40:216, 40:216] = 1.0  # face: 20..108 at 128px
        model_mask[120:, :] = 0.0         # hand over everything below row 60

        alpha = self._alpha(model_mask)

        self.assertTrue((alpha[60:, :] == 0).all())      # the hand: original
        self.assertGreater(int(alpha[58, 64]), 230)       # 2 px above it, mid-face: swapped
        self.assertLess(int(alpha[40, 21]), 160)          # at the face's own edge: still the wider fade

    def test_a_thin_wire_across_the_face_is_not_taken_for_holes(self):
        """Cut at 0.5, a slanted wire is a staircase of pixels that touch only at
        their corners: it is one thing that reaches in from outside, not islands."""
        model_mask = np.zeros((256, 256), dtype=np.float32)
        model_mask[40:216, 40:216] = 1.0
        wire = np.zeros((256, 256), dtype=np.float32)
        cv2.line(wire, (0, 60), (255, 180), 1.0, 2, cv2.LINE_AA)  # about 1 px wide at 128 px
        model_mask *= 1.0 - cv2.GaussianBlur(wire, (0, 0), 0.7)   # soft, as the model draws it

        alpha = self._alpha(model_mask)

        on_the_wire = cv2.resize(wire, (128, 128), interpolation=cv2.INTER_AREA)[30:98, 30:98] > 0.6
        self.assertLess(float(alpha[30:98, 30:98][on_the_wire].mean()), 64)  # original

    def test_an_edge_that_moves_a_little_moves_the_fade_a_little(self):
        """A hand drifting by a quarter of a pixel must not make its edge jump a whole one."""
        def hand_at(row):  # the hand's upper edge, soft as the model draws it, at this row of the 128-px crop
            model_mask = np.zeros((256, 256), dtype=np.float32)
            model_mask[40:216, 40:216] = 1.0
            rows = np.arange(256, dtype=np.float32)[:, np.newaxis]
            return np.minimum(model_mask, np.clip((row * 2 - rows) / 2 + 0.5, 0.0, 1.0))

        above = [int(self._alpha(hand_at(57 + quarter / 4))[56, 64]) for quarter in range(5)]

        self.assertLess(max(abs(b - a) for a, b in zip(above, above[1:])), 40)
        self.assertGreater(above[-1] - above[0], 60)  # and it does move

    def test_the_far_cheek_of_a_turned_face_keeps_the_wide_fade(self):
        """Its outline runs down through the middle of the crop, beside the far eye."""
        model_mask = np.zeros((256, 256), dtype=np.float32)
        model_mask[40:216, 40:178] = 1.0  # the face ends at x 88 of 128, the far eye is at 82

        alpha = self._alpha(model_mask)

        self.assertLess(int(alpha[52, 88]), 70)    # the first pixel inside the outline, on the eye row
        self.assertLess(int(alpha[52, 87]), 160)


class OccluderAutoSelectTest(unittest.TestCase):
    def _loaded(self, pass_ms, tuned=None):
        loaded = []
        with patch.object(face_swapper, "_OCCLUDERS", None), \
             patch.object(face_swapper, "OCCLUDER_NAMES", []), \
             patch.object(face_swapper, "_load_occluder", lambda name: loaded.append(name) or name), \
             patch.object(face_swapper, "_occluder_pass_ms", lambda _session: pass_ms), \
             patch.object(modules.globals, "tuned", {} if tuned is None else tuned), \
             patch.object(face_swapper, "update_status", lambda *_: None):
            face_swapper.get_occluders()
        return loaded

    def test_fast_hardware_gets_the_second_model(self):
        self.assertEqual(self._loaded(1.5), ["xseg_2", "xseg_3"])

    def test_slow_hardware_keeps_one_model(self):
        self.assertEqual(self._loaded(6.0), ["xseg_2"])

    def test_the_choice_is_kept_for_the_next_start(self):
        # A machine at the 4 ms line must not get one mask on one start and two on the next.
        tuned = {}
        self.assertEqual(self._loaded(3.9, tuned), ["xseg_2", "xseg_3"])
        self.assertEqual(self._loaded(4.4, tuned), ["xseg_2", "xseg_3"])
        self.assertEqual(list(tuned.values()), [True])

    def test_a_missing_second_model_leaves_the_first_one_working(self):
        def load(name):
            if name == "xseg_3":
                raise FileNotFoundError(name)
            return name

        with patch.object(face_swapper, "_OCCLUDERS", None), \
             patch.object(face_swapper, "OCCLUDER_NAMES", []), \
             patch.object(face_swapper, "_load_occluder", load), \
             patch.object(modules.globals, "tuned", {}), \
             patch.object(face_swapper, "_occluder_pass_ms", lambda _session: 1.5), \
             patch.object(face_swapper, "update_status", lambda *_: None):
            self.assertEqual(face_swapper.get_occluders(), ["xseg_2"])


class FaceHoldTest(unittest.TestCase):
    def _swaps_through_a_miss(self, occlusion_mask, occluders=(object(),), hold_s=None):
        """Number of swapped frames for detections: face, miss, miss."""
        if hold_s is None:
            hold_s = ui.OCCLUDED_FACE_HOLD_S
        calls = []

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"

            @staticmethod
            def swap_face(_source, _target, frame):
                calls.append("swap")
                return frame

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

        detections = iter([object(), None, None])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: frame), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(ui, "OCCLUDED_FACE_HOLD_S", hold_s), \
             patch.object(ui, "_look_now", lambda *_: True), \
             patch.object(modules.globals, "occlusion_mask", occlusion_mask), \
             patch.object(face_swapper, "_OCCLUDERS", occluders), \
             patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "many_faces", False), \
             patch.object(modules.globals, "mouth_mask", False), \
             patch.object(modules.globals, "live_async_swap", False), \
             patch.object(modules.globals, "virtual_camera", False), \
             patch.object(modules.globals, "source_path", "A"):
            # The detector runs on every frame (_look_now).
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
            worker.start()
            try:
                for _ in range(3):
                    capture_q.put(frame, timeout=5)
                    processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)
        return len(calls)

    def test_face_is_held_while_the_detector_misses(self):
        self.assertEqual(self._swaps_through_a_miss(occlusion_mask=True), 3)

    def test_without_the_mask_a_miss_drops_the_swap(self):
        self.assertEqual(self._swaps_through_a_miss(occlusion_mask=False), 1)

    def test_no_hold_when_the_mask_models_are_not_loaded(self):
        self.assertEqual(self._swaps_through_a_miss(occlusion_mask=True, occluders=False), 1)

    def test_hold_expires(self):
        # Negative, not 0: the Windows monotonic clock ticks every ~16 ms, so
        # the frames of this test can share one timestamp.
        self.assertEqual(self._swaps_through_a_miss(occlusion_mask=True, hold_s=-1.0), 1)


class VirtualCameraTest(unittest.TestCase):
    def test_frames_are_sent_and_a_failed_camera_is_retried_after_toggling(self):
        sent, opened = [], []

        class _Camera:
            device = "Fake Camera"

            def __init__(self, **kwargs):
                opened.append(kwargs)
                if len(opened) == 1:
                    raise RuntimeError("device busy")

            def send(self, frame):
                sent.append(frame.shape)

            def close(self):
                pass

        fake = type(sys)("pyvirtualcam")
        fake.Camera = _Camera
        fake.PixelFormat = type("PixelFormat", (), {"BGR": "bgr"})
        capture_q, processed_q = queue.Queue(maxsize=2), queue.Queue(maxsize=2)
        stop = threading.Event()
        frame = np.zeros((16, 32, 3), dtype=np.uint8)
        with patch.dict(sys.modules, {"pyvirtualcam": fake}), \
             patch.object(ui, "imread_unicode", lambda *_a, **_kw: None), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "many_faces", False), \
             patch.object(modules.globals, "source_path", None), \
             patch.object(modules.globals, "virtual_camera", True):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
            worker.start()
            try:
                def step():
                    capture_q.put(frame, timeout=5)
                    processed_q.get(timeout=5)
                step()                                   # open fails
                step()                                   # no retry while still on
                self.assertEqual((len(opened), sent), (1, []))
                modules.globals.virtual_camera = False
                step()
                modules.globals.virtual_camera = True
                step()                                   # retried, frame sent
                self.assertEqual(len(opened), 2)
                self.assertEqual(opened[1]["width"], 32)
                self.assertEqual(sent, [(16, 32, 3)])
            finally:
                stop.set()
                worker.wait(5000)


if __name__ == "__main__":
    unittest.main()
