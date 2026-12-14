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

import licensed  # noqa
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

    def test_coreml_keeps_its_compiled_model_and_a_broken_or_stale_copy_goes(self):
        asked, there = [], []

        def session(path, providers):
            asked.append(providers)
            if isinstance(providers[0], tuple) and "ModelCacheDirectory" in providers[0][1]:
                there.append(os.path.isdir(providers[0][1]["ModelCacheDirectory"]))  # kept from an earlier load?
                os.makedirs(providers[0][1]["ModelCacheDirectory"], exist_ok=True)   # as ONNX Runtime does
            if len(asked) == 2:  # the second load: the kept copy turns out broken
                raise RuntimeError("could not read the kept model")
            return path

        coreml = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram"}), "CPUExecutionProvider"]
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(face_swapper, "models_dir", folder), \
             patch.dict(face_swapper.OCCLUDER_SHA256, {"xseg_2": hashlib.sha256(b"good").hexdigest()}), \
             patch("modules.onnx_optimize.optimize_for_coreml", lambda path, **_kw: path), \
             patch("modules.processors.frame._onnx_enhancer.build_provider_config", lambda: list(coreml)), \
             patch.object(onnxruntime, "InferenceSession", session):
            with open(os.path.join(folder, "xseg_2.onnx"), "wb") as handle:
                handle.write(b"good")
            stale, other = (os.path.join(folder, "coreml-cache", name) for name in ("xseg_2-1-1", "xseg_3-1-1"))
            os.makedirs(stale)
            os.makedirs(other)
            face_swapper._load_occluder("xseg_2")
            kept = asked[0][0][1]["ModelCacheDirectory"]
            self.assertEqual(os.path.dirname(kept), os.path.join(folder, "coreml-cache"))
            self.assertTrue(os.path.basename(kept).startswith("xseg_2-"))
            self.assertEqual(asked[0][0][1]["ModelFormat"], "MLProgram")     # the other options stay
            self.assertEqual(asked[0][1], "CPUExecutionProvider")
            self.assertFalse(os.path.exists(stale))                         # of this model's file as it was before
            self.assertTrue(os.path.exists(other))                          # another model's: not touched
            self.assertTrue(os.path.isdir(kept))
            face_swapper._load_occluder("xseg_2")
            self.assertEqual(asked[1][0][1]["ModelCacheDirectory"], kept)   # the next start finds the same folder
            self.assertEqual(there, [False, True])                          # still there: its own folder is not cleaned away
            self.assertEqual(asked[2], coreml)                              # that copy was broken: compiled afresh
            self.assertFalse(os.path.exists(kept))                          # and the broken copy is gone
            with open(os.path.join(folder, "xseg_2.onnx"), "ab") as handle:  # same content for the check, another file
                pass
            os.utime(os.path.join(folder, "xseg_2.onnx"), ns=(1, 1))
            face_swapper._load_occluder("xseg_2")
            self.assertNotEqual(asked[3][0][1]["ModelCacheDirectory"], kept)  # a changed file never meets the old copy
            with patch.object(onnxruntime, "__version__", "9.9.9"):
                face_swapper._load_occluder("xseg_2")
            self.assertNotEqual(asked[4][0][1]["ModelCacheDirectory"], asked[3][0][1]["ModelCacheDirectory"])  # nor a new ONNX Runtime
            self.assertFalse(os.path.exists(asked[3][0][1]["ModelCacheDirectory"]))

    def test_other_providers_get_their_options_as_before(self):
        asked = []
        openvino = [("OpenVINOExecutionProvider", {"device_type": "AUTO"}), "CPUExecutionProvider"]
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(face_swapper, "models_dir", folder), \
             patch.dict(face_swapper.OCCLUDER_SHA256, {"xseg_2": hashlib.sha256(b"good").hexdigest()}), \
             patch("modules.onnx_optimize.optimize_for_coreml", lambda path, **_kw: path), \
             patch("modules.processors.frame._onnx_enhancer.build_provider_config", lambda: list(openvino)), \
             patch.object(onnxruntime, "InferenceSession", lambda path, providers: asked.append(providers) or path):
            with open(os.path.join(folder, "xseg_2.onnx"), "wb") as handle:
                handle.write(b"good")
            os.makedirs(os.path.join(folder, "coreml-cache", "xseg_2-1-1"))
            face_swapper._load_occluder("xseg_2")
            self.assertEqual(asked, [openvino])
            self.assertTrue(os.path.exists(os.path.join(folder, "coreml-cache", "xseg_2-1-1")))  # nothing is cleaned without CoreML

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


class CoveredFaceTest(unittest.TestCase):
    """A hand in front of the face: the face is remembered as it last looked
    uncovered, and that is what a covered one is completed from."""

    def setUp(self):
        from insightface.utils import face_align
        self.align = face_align
        self.clock = [1000.0]
        for target, name, value in ((face_swapper, "_WHOLE", {False: [], True: []}),
                                    (face_swapper.time, "monotonic", lambda: self.clock[0])):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # A face of its own shape (a long nose, a wide mouth), 2.2 times the template's size.
        own = face_align.arcface_dst + np.float32([[0, 0], [0, 0], [0, 4], [-3, 1], [3, 1]])
        self.kps = np.float32(own * 2.2 + [90, 60])
        self.visible = None  # (x0, y0, x1, y1) of the frame that shows; None: all of it

    def mask(self, frame, M, size):
        """The mask model's stand-in: the face shows inside ``self.visible``."""
        shows = np.zeros(frame.shape[:2], np.uint8)
        x0, y0, x1, y1 = self.visible or (0, 0, frame.shape[1], frame.shape[0])
        shows[y0:y1, x0:x1] = 255
        return cv2.warpAffine(shows, M, (size, size), flags=cv2.INTER_NEAREST, borderValue=255)

    def frame(self, value):
        """A picture around ``value`` (25 either way) that differs from place
        to place, so that a crop cut a pixel off is another picture."""
        y, x = np.mgrid[:480, :480]
        return np.repeat(np.uint8(value + 25 * np.sin(x / 9.0 + y / 14.0))[..., None], 3, axis=2)

    def picture(self, crop):
        """Which frame a crop was cut from: the ``value`` it was made around."""
        return int(round(float(crop.mean()) / 10.0)) * 10

    def note(self, value, kps=None, size=128, mask=None, live=False):
        """One frame of the film: its mask made and noted, as swap_face does beside the swap."""
        kps = np.float32(self.kps if kps is None else kps)
        with patch.object(face_swapper, "occlusion_alpha", mask or self.mask):
            return face_swapper._mask_noting(self.frame(value), self.align.estimate_norm(kps, size), size, kps, live)

    def showing(self, share, hand=True):
        """A 128-px mask with about ``share`` of the face's middle left to see:
        covered from the chin up (a hand: over the mouth's corners from the
        first row on), or with ``hand=False`` from the top down (hair: every
        key point stays in the open)."""
        middle, alpha = face_swapper._face_middle(), np.full((128, 128), 255, np.uint8)
        for row in (range(127, 0, -1) if hand else range(0, 48)):
            if (alpha * middle).sum() / (255.0 * middle.sum()) <= share:
                break
            alpha[row] = 0
        return alpha

    def completed(self, kps=None):
        """Whether the next frame of the face at ``kps`` is completed from a remembered one."""
        return face_swapper._uncover(self.frame(200), np.float32(self.kps if kps is None else kps), 128)[1] is not None

    def resized(self, by):
        """The face ``by`` times as large, its eyes' centre where it was."""
        centre = self.kps[:2].mean(axis=0)
        return np.float32(centre + (self.kps - centre) * by)

    def test_a_face_is_remembered_at_its_fullest_and_covered_means_a_key_point_covered_and_less_to_see(self):
        whole = face_swapper._WHOLE[False]
        see = lambda value, share, kps=None, hand=True: self.note(value, kps, mask=lambda *_a: self.showing(share, hand))  # noqa: E731
        see(50, 1.0)                                                # uncovered: remembered, nothing to complete
        self.assertEqual(len(whole), 1)
        self.assertFalse(self.completed())
        see(200, 0.5)
        self.assertEqual(self.picture(whole[0]["crop"]), 50)        # the uncovered picture stays, not the hand's
        self.assertTrue(self.completed())
        self.assertTrue(self.completed(self.kps + 20))              # the same face a little further on
        self.assertFalse(self.completed(self.kps + 200))            # not a face elsewhere
        self.assertFalse(self.completed(self.resized(0.5)))         # nor one half the size in its place
        long_nosed = self.kps + np.float32([[0, 0], [0, 0], [0, 6], [0, 0], [0, 0]])
        see(90, 0.99, long_nosed, hand=False)                       # about as much to see: the fresher view,
        self.assertEqual(self.picture(whole[0]["crop"]), 90)        # its picture, its mask and its key points
        np.testing.assert_array_equal(whole[0]["was"], self.showing(0.99, hand=False))
        M = self.align.estimate_norm(long_nosed, 128)
        np.testing.assert_allclose(whole[0]["layout"], long_nosed @ M[:, :2].T + M[:, 2], atol=1e-3)
        self.assertGreater(float(np.abs(whole[0]["layout"] - self.kps @ M[:, :2].T - M[:, 2]).max()), 1.0)
        self.assertFalse(self.completed())
        for share, hand in ((0.95, False), (0.95, True), (0.85, False)):
            # Less to see, yet not covered: a little missing at the chin, or a
            # lot with every key point in the open (hair, a turned head).
            see(120, share, hand=hand)
            self.assertEqual(self.picture(whole[0]["crop"]), 90, (share, hand))
            self.assertFalse(self.completed(), (share, hand))

        def a_corner_of_the_mouth_part_hidden(*_a):  # and a lot missing elsewhere: covered
            alpha = self.showing(0.85, hand=False)
            M = self.align.estimate_norm(self.kps, 128)
            x, y = np.rint(self.kps[3] @ M[:, :2].T + M[:, 2]).astype(int)
            alpha[y - 3:y + 4, x + 2:x + 4] = 0     # 2 of the 7 columns around it
            return alpha

        self.note(200, mask=a_corner_of_the_mouth_part_hidden)
        self.assertTrue(self.completed())
        for _second in range(10):                                   # a hand resting at the mouth, little hidden
            self.clock[0] += 1.0                                    # (within half of COVER_MISSING: no longer covered),
            see(120, 0.97)                                          # however long: its best stands
        self.assertEqual(whole[0]["shown"], 1.0)
        self.assertFalse(self.completed())
        see(200, 0.9)                                               # over the mouth and a tenth missing: covered
        self.assertTrue(self.completed())
        see(60, 0.7, self.kps + 200, hand=False)                    # a face first seen half hidden is not remembered,
        see(60, 0.9, self.kps + 200)                                # nor one with its mouth covered
        self.assertEqual(len(whole), 1)
        see(70, 0.85, self.kps + 200, hand=False)                   # mostly visible: remembered, to be bettered
        self.assertEqual(len(whole), 2)
        see(80, 1.0, self.kps + 200)
        self.assertEqual([w["shown"] for w in whole], [1.0, 1.0])
        # Under a hand the face stays remembered as it was, however long the
        # hand stays and wherever the head goes meanwhile.
        for second in range(1, 6):
            self.clock[0] += 1.0
            see(200, 0.5, self.kps + 30 * second)
            self.assertTrue(self.completed(self.kps + 30 * second), second)
        self.assertEqual(len(whole), 1)                             # the other face, not seen for 5 s, is forgotten
        self.assertEqual((self.picture(whole[0]["crop"]), whole[0]["shown"]), (90, 1.0))
        # With every key point in the open its best comes down: a face that reads
        # lower for good (turned, other light, someone else) becomes the remembered one.
        there = self.kps + 150
        for half_second in range(12):
            self.clock[0] += 0.5
            see(110, 0.9, there, hand=False)
            self.assertFalse(self.completed(there))
            if half_second == 3:
                self.assertEqual(self.picture(whole[0]["crop"]), 90)    # not in 2 seconds,
        self.assertEqual(self.picture(whole[0]["crop"]), 110)           # in 6
        self.assertLess(whole[0]["shown"], 0.93)
        see(200, 0.75, there)                                       # and a hand is told by what that one showed
        self.assertTrue(self.completed(there))
        self.assertEqual(self.picture(whole[0]["crop"]), 110)
        self.clock[0] += face_swapper.WHOLE_KEEP_S + 0.1            # not seen for a while: forgotten
        self.assertFalse(self.completed(there))
        self.assertEqual(whole, [])
        self.assertIsNone(self.note(50, mask=lambda *_a: None))     # no mask: nothing noted
        self.assertEqual(whole, [])

    def nose_aside(self, by):
        """The face with its nose ``by`` eye distances to one side: about 0.2 at 25 degrees, 0.3 at 35, 0.45 at 45."""
        kps = self.kps.copy()
        kps[2, 0] += by * float(np.linalg.norm(self.kps[1] - self.kps[0]))
        return kps

    @staticmethod
    def side_hidden(left=False):
        """A mask with one eye and what is beyond it not face: a hand there, or a turned head's own outline."""
        def mask(*_a):
            alpha = np.full((128, 128), 255, np.uint8)
            alpha[:, slice(None, 52) if left else slice(76, None)] = 0
            return alpha
        return mask

    def test_a_head_turned_far_aside_is_not_taken_for_covered(self):
        centre = self.kps.mean(axis=0)
        z = (self.kps[:, 0] - centre[0] + 1j * (self.kps[:, 1] - centre[1])) * np.exp(1j * np.deg2rad(40.0))
        tilted = np.float32(np.stack([z.real, z.imag], axis=1) + centre)  # the head on one side, facing the camera
        aside, hidden = self.nose_aside, self.side_hidden
        # Each case: the looks with every key point in the open, then the
        # look with one side hidden. Facing the camera, or turned a little,
        # something is in front of that eye. Turned far aside, it is the
        # head's own outline, and nothing to complete: to either side, seen
        # there or on its way there. The face finder's guess for a covered
        # nose can land far aside too: that alone says nothing.
        for case, (seen, then, mask, covered) in enumerate((
                ([self.kps], self.kps, hidden(), True),
                ([self.kps], aside(0.25), hidden(), True),
                ([tilted], tilted, hidden(), True),
                ([aside(0.4)], aside(0.4), hidden(), False),
                ([aside(-0.4)], aside(-0.4), hidden(left=True), False),
                ([self.kps, aside(0.12)], aside(0.4), hidden(), False),     # turning: 0, 0.12, and now out of sight
                ([aside(-0.12), aside(0.12)], aside(0.4), hidden(), False),  # the same, from the other side
                ([self.kps, aside(0.2)], aside(0.2), hidden(), True),       # turning as a hand arrives, not far
                ([self.kps, self.kps], aside(0.4), hidden(), True))):       # stood still: the nose is a guess
            face_swapper.forget_faces()
            for kps in seen:
                self.note(50, kps)
            self.note(200, then, mask=mask)
            self.assertEqual(face_swapper._WHOLE[False][0]["covered"], covered, case)
            self.assertEqual(self.completed(then), covered, case)

    def test_a_quick_turn_whose_last_readings_stop_short_of_far_aside_is_not_taken_for_covered(self):
        less = lambda *_a: self.showing(0.9, hand=False)  # noqa: E731
        whole = face_swapper._WHOLE[False]

        def nose_and_mouth_hidden(*_a):  # a hand from just above the nose down
            alpha = np.full((128, 128), 255, np.uint8)
            alpha[64:] = 0
            return alpha

        def nose_hidden(left=False):  # the nose past the cheek's outline, the far eye still showing
            def mask(*_a):
                alpha = np.full((128, 128), 255, np.uint8)
                alpha[62:82, slice(None, 68) if left else slice(60, None)] = 0
                return alpha
            return mask

        # Each case: the remembered view, the last looks with the eyes and the
        # nose in the open (showing less, so they do not replace it), then
        # this frame. A quick turn with noisy key points: the last two
        # readings stop just short of ASIDE, and this frame is far past it
        # with the far eye or the nose hidden and the mouth's near corner in
        # the open: the head's own outline, to either side. A hand over the
        # nose and the mouth hides that corner too: a face at 35 degrees with
        # its nose guessed further out is still covered.
        for case, (remembered, last, then, mask, covered) in enumerate((
                (0.26, 0.33, 0.5, self.side_hidden(), False),
                (-0.26, -0.33, -0.5, self.side_hidden(left=True), False),
                (0.26, 0.33, 0.5, nose_hidden(), False),
                (-0.26, -0.33, -0.5, nose_hidden(left=True), False),
                (0.3, 0.3, 0.45, nose_and_mouth_hidden, True),
                (-0.3, -0.3, -0.45, nose_and_mouth_hidden, True))):
            face_swapper.forget_faces()
            self.note(50, self.nose_aside(remembered))
            for _frame in range(2):
                self.note(120, self.nose_aside(last), mask=less)
            self.assertEqual(self.picture(whole[0]["crop"]), 50, case)
            there, before = whole[0]["asides"]
            self.assertAlmostEqual(there, before, delta=1e-6, msg=case)
            if not covered:
                self.assertLess(abs(there), face_swapper.ASIDE, case)
                self.assertLessEqual(abs(there - face_swapper._aside(whole[0]["layout"])), face_swapper.TURNED, case)
            else:
                self.assertGreater(abs(there), face_swapper.ASIDE - face_swapper.ASIDE_TURNING, case)
            self.note(200, self.nose_aside(then), mask=mask)
            self.assertEqual(whole[0]["covered"], covered, case)
            self.assertEqual(self.completed(self.nose_aside(then)), covered, case)

    def covering(self, share, kps=None):
        """A mask with a corner of the mouth hidden (something resting there)
        and about ``share`` of the face's middle showing in all."""
        kps = self.kps if kps is None else kps
        alpha = np.full((128, 128), 255, np.uint8)
        M = self.align.estimate_norm(kps, 128)
        x, y = np.rint(kps[4] @ M[:, :2].T + M[:, 2]).astype(int)
        alpha[y - 3:y + 4, x - 3:x + 4] = 0
        middle = face_swapper._face_middle()
        alpha = np.uint8(np.rint(alpha * (share * middle.sum() / float((alpha / 255.0 * middle).sum()))))
        return lambda *_a: alpha

    def test_a_resting_cover_read_about_at_the_limit_stays_covered(self):
        whole = face_swapper._WHOLE[False]
        self.note(50)
        best, limit = whole[0]["shown"], face_swapper.COVER_MISSING
        covered = []
        for frame in range(30):  # the mask's reading of it wobbles about the limit
            self.note(200, mask=self.covering(best - limit + (0.01 if frame % 2 else -0.01)))
            covered.append(whole[0]["covered"])
        self.assertTrue(covered[0])
        self.assertEqual(sum(a != b for a, b in zip(covered, covered[1:])), 0)
        self.assertTrue(self.completed())

    def test_a_covered_face_is_uncovered_once_it_shows_within_half_the_limit_of_its_best(self):
        whole = face_swapper._WHOLE[False]
        self.note(50)
        best, limit = whole[0]["shown"], face_swapper.COVER_MISSING
        for share, covered in ((best - 0.75 * limit, False),    # a little less: not covered,
                               (best - 1.25 * limit, True),     # clearly less: covered,
                               (best - 0.75 * limit, True),     # and so it stays a little less,
                               (best - 0.25 * limit, False),    # until within half the limit,
                               (best - 0.75 * limit, False),    # from where it takes clearly less again
                               (best - 1.25 * limit, True)):
            self.note(200, mask=self.covering(share))
            self.assertEqual(whole[0]["covered"], covered, share)
            self.assertEqual(self.completed(), covered, share)
        # That is how much it shows, not how far it has turned: covered, the
        # head turns a little more than TURNED, and the face is not covered.
        turned = self.nose_aside(0.125)
        self.note(200, turned, mask=self.covering(best - 0.75 * limit, turned))
        self.assertGreater(abs(whole[0]["asides"][0] - face_swapper._aside(whole[0]["layout"])), face_swapper.TURNED)
        self.assertFalse(whole[0]["covered"])
        self.assertFalse(self.completed(turned))

    def test_a_remembered_view_serves_the_face_turned_as_it_is_in_it(self):
        whole = face_swapper._WHOLE[False]
        less = lambda *_a: self.showing(0.9, hand=False)  # noqa: E731
        turned = self.nose_aside(0.2)

        def a_corner_of_the_mouth_hidden(kps):  # something small that stays: a microphone
            def mask(*_a):
                alpha = self.showing(0.85, hand=False)
                M = self.align.estimate_norm(kps, 128)
                x, y = np.rint(kps[4] @ M[:, :2].T + M[:, 2]).astype(int)
                alpha[y - 3:y + 4, x - 3:x + 4] = 0
                return alpha
            return mask

        self.note(50)
        self.note(120, mask=less)                                   # facing as before and showing less: the fuller view stays
        self.assertEqual((self.picture(whole[0]["crop"]), whole[0]["shown"]), (50, 1.0))
        self.note(200, mask=a_corner_of_the_mouth_hidden(self.kps))
        self.assertTrue(self.completed())                           # covered, as far as the app can tell
        # The head turns with that corner still hidden: less shows because
        # it has turned, and the view facing the camera is not one to put
        # its key points by.
        self.note(200, turned, mask=a_corner_of_the_mouth_hidden(turned))
        self.assertFalse(whole[0]["covered"])
        self.assertFalse(self.completed(turned))
        self.note(120, turned, mask=less)                           # turned with every key point in the open: that
        self.assertEqual(self.picture(whole[0]["crop"]), 120)       # view is the remembered one at once,
        self.assertAlmostEqual(whole[0]["shown"], 0.9, delta=0.02)  # with what it shows as the face's best
        M = self.align.estimate_norm(turned, 128)
        np.testing.assert_allclose(whole[0]["layout"], turned @ M[:, :2].T + M[:, 2], atol=1e-3)
        self.note(200, turned, mask=a_corner_of_the_mouth_hidden(turned))
        self.assertFalse(self.completed(turned))                    # 0.85 of 0.9: not clearly less
        self.note(200, turned, mask=self.side_hidden())
        self.assertTrue(self.completed(turned))                     # a hand over that eye: completed from the turned view

    def test_a_face_of_live_and_one_of_a_file_at_the_same_place_are_remembered_apart(self):
        self.note(50, live=True)                                    # the camera's face,
        self.note(120)                                              # a file's (saved while Live runs), same place
        self.visible = (0, 0, 480, int(self.kps[2, 1]))             # a hand over the camera person's mouth
        self.note(200, live=True)
        self.assertFalse(self.completed())                          # the file's face has nothing over it
        crop = face_swapper._uncover(self.frame(200), self.kps, 128, True)[1]
        self.assertEqual(self.picture(crop[100:]), 50)              # completed from the camera's face, not the file's
        # Several threads on a file's frames (no order to go by) leave Live's memory working.
        with patch.object(face_swapper, "_IN_ORDER", False):
            self.assertIsNotNone(face_swapper._uncover(self.frame(200), self.kps, 128, True)[1])
            self.visible = None                                     # the hand is gone
            self.note(200, live=True)
            self.assertFalse(face_swapper._WHOLE[True][0]["covered"])

    def test_of_two_faces_in_reach_the_nearer_is_the_one_remembered(self):
        for by in (0.75, 1.0):                                      # a smaller face, or one as large,
            face_swapper.forget_faces()
            self.visible = None
            self.note(50)
            for aside in (240, 190, 140, 90, 50, 30):               # comes up close beside it
                behind = self.resized(by) + np.float32([aside, 5])
                self.note(120, behind)
            self.assertEqual(len(face_swapper._WHOLE[False]), 2)
            self.assertEqual([self.picture(w["crop"]) for w in face_swapper._WHOLE[False]], [50, 120])
            self.visible = (0, 0, 480, int(behind[2, 1]))           # its mouth goes behind something
            self.note(200, behind)
            self.assertEqual([w["covered"] for w in face_swapper._WHOLE[False]], [False, True], by)
            self.assertFalse(self.completed())                      # the first face has nothing over it
            self.assertEqual(self.picture(face_swapper._uncover(self.frame(200), behind, 128)[1][100:]), 120)
        # The nearest by place can be a face of another size (far behind): not that one.
        face_swapper.forget_faces()
        self.visible = None
        self.note(50)
        self.note(120, self.resized(0.4) + np.float32([10, 0]))
        moved = self.kps + np.float32([25, 0])
        self.visible = (0, 0, 480, int(moved[2, 1]))
        self.note(200, moved)
        self.assertEqual([w["covered"] for w in face_swapper._WHOLE[False]], [True, False])

    def test_covered_key_points_go_where_the_remembered_face_had_them_and_the_model_gets_a_whole_face(self):
        # The head has moved since it was last seen uncovered (off by 0.6 px at most, of 77 between the eyes);
        # or moved, turned and come closer in that one frame (the turn and size are held a little: 3 px of 85).
        for size, turn, near in ((128, 1.0, 0.6), (256, 1.0, 0.6), (128, 1.1 * np.exp(1j * np.deg2rad(4.0)), 3.0)):
            face_swapper.forget_faces()
            self.visible = None
            self.note(50, size=size)
            kps, crop = face_swapper._uncover(self.frame(50), self.kps, size)
            np.testing.assert_array_equal(kps, self.kps)
            self.assertIsNone(crop)                                 # not covered: swapped as usual
            # A hand covers it from under the eyes down.
            z = (self.kps[:, 0] + 1j * self.kps[:, 1]) * turn + (12 - 30j)
            truth = np.float32(np.stack([z.real, z.imag], axis=1))
            found = truth.copy()
            found[2:] += [9, 6]                                     # the face finder's guess under the hand
            hand = int(truth[:2, 1].max() + 0.45 * (truth[2, 1] - truth[:2, 1].max()))
            self.visible = (0, 0, 480, hand)
            self.note(200, found, size)                             # the frame the hand arrives in: drawn as before, noted
            kps, crop = face_swapper._uncover(self.frame(200), found, size)   # the next one
            np.testing.assert_array_equal(kps[:2], found[:2])       # the eyes show: the finder's own
            self.assertLess(float(np.abs(kps[2:] - truth[2:]).max()), near, (size, turn))  # the rest: as the face had them
            self.assertEqual(crop.shape, (size, size, 3))
            # The crop is cut where the placed points put the face. What shows in it is the camera's own picture,
            # what the hand covers is the remembered face, cut where that face was.
            M = self.align.estimate_norm(kps, 128) * (size / 128.0)
            now = cv2.warpAffine(self.frame(200), M, (size, size), borderValue=0.0)
            then = cv2.warpAffine(self.frame(50), self.align.estimate_norm(self.kps, 128), (128, 128), borderMode=cv2.BORDER_REPLICATE)
            if size != 128:
                then = cv2.resize(then, (size, size), interpolation=cv2.INTER_CUBIC)
            shows = self.mask(self.frame(200), M, size)
            well = np.ones((size // 32 + 3, size // 32 + 3), np.uint8)  # away from the edge of the hand
            open_, under = cv2.erode(shows, well) == 255, cv2.erode(255 - shows, well) == 255
            np.testing.assert_array_equal(crop[open_], now[open_])
            self.assertLess(int(np.abs(crop[under].astype(int) - then[under]).max()), 3, (size, turn))
            self.assertGreater(int(under.sum()), size * size // 4)
            self.assertGreater(int(open_.sum()), size * size // 8)

    def test_what_was_not_face_in_the_remembered_view_is_not_taken_from_it(self):
        # Hair over the forehead then and now, a hand over the mouth now: the hair stays the camera's own.
        self.visible = (0, 120, 480, 480)
        self.note(50)
        hand = int(self.kps[2, 1])
        self.visible = (0, 120, 480, hand)
        self.note(200)
        kps, crop = face_swapper._uncover(self.frame(200), self.kps, 128)
        M = self.align.estimate_norm(kps, 128)
        now = cv2.warpAffine(self.frame(200), M, (128, 128), borderValue=0.0)
        then = cv2.warpAffine(self.frame(50), M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
        hair, under = int((M @ [0, 120, 1])[1]) - 4, int((M @ [0, hand, 1])[1]) + 4
        self.assertGreater(hair, 12)
        np.testing.assert_array_equal(crop[:hair], now[:hair])
        np.testing.assert_array_equal(crop[under:], then[under:])

    def test_a_point_at_the_edge_of_the_hand_is_part_the_finders_part_the_remembered_one(self):
        self.note(50)
        found = self.kps.copy()
        found[2] += [8, 0]                                          # the nose: guessed 8 px off
        placed = []
        for edge in (-12, 0, 1, 2, 3, 4, 5, 6, 12):                 # the hand's edge passing over the nose
            self.visible = (0, 0, 480, int(self.kps[2, 1]) + edge)
            self.note(200, found)
            placed.append(float(face_swapper._uncover(self.frame(200), found, 128)[0][2, 0] - self.kps[2, 0]))
        self.assertLess(abs(placed[0]), 0.6)                        # covered: where the face had it
        self.assertAlmostEqual(placed[-1], 8.0, places=3)           # in the open: the finder's own
        self.assertEqual(placed, sorted(placed))                    # and step by step in between, not in one jump
        self.assertGreaterEqual(len({round(p, 1) for p in placed if 0.5 < p < 7.5}), 2, placed)

    def test_with_one_point_showing_the_face_is_placed_turned_and_sized_as_it_last_was(self):
        guesses = np.float32([[0, 0], [11, -8], [-9, 12], [14, 10], [-12, 7]])  # the face finder's, under the hand

        def one_point(truth, right=15):
            """The face at ``truth`` with only its first key point showing: (found, placed, crop)."""
            x, y = truth[0].astype(int)
            self.visible = (x - 14, y - 14, x + right, y + 15)
            self.note(200, truth + guesses)
            return (truth + guesses, *face_swapper._uncover(self.frame(200), truth + guesses, 128))

        self.note(50)
        truth = self.kps + np.float32([15, 9])
        found, kps, crop = one_point(truth)
        self.assertLess(float(np.abs(kps - truth).max()), 0.6)
        self.assertIsNotNone(crop)
        # Nothing showing at all: the finder's points stay, there is nothing to place them by.
        self.visible = (0, 0, 1, 1)
        self.note(200, found)
        kps, crop = face_swapper._uncover(self.frame(200), found, 128)
        np.testing.assert_array_equal(kps, found)
        self.assertIsNotNone(crop)
        # Half of one point showing: the others go part of the way only.
        face_swapper.forget_faces()
        self.visible = None
        self.note(50)
        found, kps, _crop = one_point(truth, right=1)
        part = float(np.linalg.norm(kps[4] - found[4]) / np.linalg.norm(truth[4] - found[4]))
        self.assertTrue(0.05 < part < 0.8, part)
        # Seen uncovered again from closer: placed at that size.
        self.visible = None
        self.note(60, self.resized(1.2))
        _found, kps, _crop = one_point(self.resized(1.2) + np.float32([15, 9]))
        self.assertLess(float(np.abs(kps - (self.resized(1.2) + np.float32([15, 9]))).max()), 0.6)
        # Come closer under the hand, the eyes still showing: placed at about that size
        # (27 px off at the size it had uncovered).
        face_swapper.forget_faces()
        self.visible = None
        self.note(50)
        closer = self.resized(1.3)
        self.visible = (0, 0, 480, int(closer[1, 1] + 0.45 * (closer[2, 1] - closer[1, 1])))
        self.note(200, closer + guesses * [[0], [0], [1], [1], [1]])
        face_swapper._uncover(self.frame(200), np.float32(closer + guesses * [[0], [0], [1], [1], [1]]), 128)
        _found, kps, _crop = one_point(closer)
        self.assertLess(float(np.abs(kps - closer).max()), 6.0)

    def test_frames_swapped_by_several_threads_at_once_use_no_memory(self):
        import modules.processors.frame.core as frame_core
        whole = face_swapper._WHOLE[False]
        self.note(50)
        self.visible = (0, 0, 480, int(self.kps[2, 1]))
        self.note(200)
        self.assertTrue(self.completed())
        with patch.object(face_swapper, "_IN_ORDER", False):
            self.assertFalse(self.completed())                      # there is no frame before to go by
            del whole[:]
            self.visible = None
            self.assertIsNotNone(self.note(50))                     # the mask is made as ever, and nothing noted
            self.assertEqual(whole, [])
        # The path that writes a video's frames to disk swaps them on several threads.
        seen = []

        def frames(*_a):
            seen.append((face_swapper._IN_ORDER, list(whole)))
            if len(seen) == 3:
                raise RuntimeError("the video failed")

        face_swapper._WHOLE[True].append("Live's")                  # Live runs meanwhile: its faces stay
        for threads, in_order in ((4, False), (1, True), (2, False)):
            self.visible = None
            self.note(50)
            with patch.object(modules.globals, "execution_threads", threads), \
                 patch.object(frame_core, "process_video", frames), \
                 patch.object(face_swapper, "update_status", lambda *_: None):
                try:
                    face_swapper.process_video("source.jpg", [])
                except RuntimeError:
                    self.assertEqual(len(seen), 3)
            self.assertEqual(seen[-1], (in_order, []))              # and with the last file's faces forgotten
            self.assertEqual(face_swapper._WHOLE[True], ["Live's"])
            self.assertTrue(face_swapper._IN_ORDER)                 # back on afterwards, also after a failure

    def test_a_picture_a_video_a_preview_and_a_live_session_start_with_no_face_remembered(self):
        import contextlib
        import io
        import modules.processors.frame.core as frame_core
        files, live = face_swapper._WHOLE[False], face_swapper._WHOLE[True]
        live.append("Live's")                                       # a file is saved while Live runs: Live's faces stay
        self.note(50)
        with patch.object(face_swapper, "imread_unicode", lambda *_a, **_k: None), \
             patch.object(face_swapper, "update_status", lambda *_: None):
            face_swapper.process_image("source.jpg", "no.jpg", "out.jpg")
        self.assertEqual((files, live), ([], ["Live's"]))
        self.note(50)
        with patch.object(frame_core, "get_frame_processors_modules", lambda *_: [face_swapper]), \
             patch("modules.utilities.get_video_dimensions", side_effect=RuntimeError("no video")), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(frame_core.process_video_in_memory("", "no.mp4", 30.0))
        self.assertEqual(files, [])
        tries = []

        def pipe(*_a):  # the video's frames: a card's own encoder fails at the end, the video is made again
            tries.append(list(files))
            self.visible = None
            self.note(50)
            return len(tries) == 2

        with patch.object(frame_core, "get_frame_processors_modules", lambda *_: [face_swapper]), \
             patch("modules.utilities.get_video_dimensions", return_value=(64, 64)), \
             patch("modules.utilities.estimate_frame_count", return_value=1), \
             patch.object(modules.globals, "execution_providers", ["CUDAExecutionProvider"]), \
             patch.object(modules.globals, "video_encoder", "libx264"), \
             patch.object(frame_core, "_run_pipe_pipeline", pipe), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(frame_core.process_video_in_memory("", "no.mp4", 30.0))
        self.assertEqual(tries, [[], []])

        class _Stop(Exception):
            pass

        def process_frame(*_a):  # the slider of the preview: any frame of the video, in any order
            self.assertEqual((files, live), ([], ["Live's"]))
            raise _Stop

        self.note(50)
        swapper = SimpleNamespace(forget_faces=face_swapper.forget_faces, process_frame=process_frame)
        with patch.object(frame_core, "get_frame_processors_modules", lambda *_: [swapper]), \
             patch.object(modules.globals, "source_path", "source.jpg"), \
             patch.object(modules.globals, "target_path", "target.mp4"), \
             patch.object(modules.globals, "nsfw_filter", False), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(ui, "get_video_frame", lambda *_: self.frame(200)), \
             patch.object(ui, "imread_unicode", lambda *_a, **_k: self.frame(50)), \
             patch.object(ui, "get_source_face", lambda *_: object()):
            with self.assertRaises(_Stop):
                ui.PreviewWindow.refresh_frame(SimpleNamespace(), 40)

        self.note(50)
        capture_q, processed_q, stop = queue.Queue(maxsize=2), queue.Queue(maxsize=2), threading.Event()
        lives = []                                                  # whose faces a swap on the worker's thread would be
        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: None), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: lives.append(face_swapper._live())), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "many_faces", False), \
             patch.object(modules.globals, "source_path", None), \
             patch.object(modules.globals, "virtual_camera", False):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
            worker.start()
            try:
                capture_q.put(np.zeros((16, 32, 3), np.uint8), timeout=5)
                processed_q.get(timeout=5)
                self.assertEqual(live, [])                          # a live session starts with none of its own,
                live.append("this session's")
                capture_q.put(np.zeros((16, 32, 3), np.uint8), timeout=5)
                processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)
        self.assertEqual(lives, [True, True])                       # its swaps remember Live's faces,
        self.assertFalse(face_swapper._live())                      # this thread's a file's
        self.assertEqual(live, ["this session's"])                  # keeps them from frame to frame,
        self.assertEqual(len(files), 1)                             # and leaves a file's alone

    def test_swap_face_gives_the_swap_model_the_completed_face_and_pastes_where_it_was_placed(self):
        placed = self.kps + np.float32([10, 0])
        given, masked, uncovered = [], [], []
        self.addCleanup(setattr, face_swapper.LIVE_THREAD, "on", False)

        class _Swapper:
            input_size = (128, 128)

            def get(self, *_a, **_k):
                raise AssertionError("the swap model was given the frame's own crop")

        def swap_aligned(_swapper, _source, aimg, boost=1):
            given.append((aimg, boost))
            return np.full((*aimg.shape[:2], 3), 250, np.uint8)

        frame = np.full((400, 400, 3), 10, np.uint8)
        target = SimpleNamespace(kps=self.kps)
        source = SimpleNamespace(normed_embedding=np.ones(512, dtype=np.float32))
        # The mask beside the swap (CPU) or after it (CUDA); the face as the model takes it, or a close one in four
        # tiles; a file's frame, or (the second and third) Live's, whose faces are remembered apart.
        for providers, boost in ((["CPUExecutionProvider"], 1), (["CUDAExecutionProvider", "CPUExecutionProvider"], 1),
                                 (["CPUExecutionProvider"], 2)):
            size = 128 * boost
            face_swapper.LIVE_THREAD.on = live = len(uncovered) > 0
            completed = np.full((size, size, 3), 77, np.uint8)
            mask = np.full((size, size), 255, np.uint8)
            mask[size // 2:] = 0

            def mask_noting(_frame, M, size, kps, live, mask=mask):
                masked.append((M, size, kps, live))
                return mask

            def uncover(_frame, _kps, _size, live, completed=completed):
                uncovered.append(live)
                return placed, completed

            del given[:], masked[:]
            uncovered.append(None)
            with patch.object(modules.globals, "occlusion_mask", True), \
                 patch.object(modules.globals, "execution_providers", providers), \
                 patch.object(modules.globals, "opacity", 1.0), \
                 patch.object(modules.globals, "mouth_mask", False), \
                 patch.object(modules.globals, "poisson_blend", False), \
                 patch.object(face_swapper, "_OCCLUDERS", [object()]), \
                 patch.object(face_swapper, "_HAS_TORCH_CUDA", False), \
                 patch.object(face_swapper, "COLOR_MATCH", False), \
                 patch.object(face_swapper, "_boost", lambda *_a, boost=boost: boost), \
                 patch.object(face_swapper, "get_face_swapper", lambda: _Swapper()), \
                 patch.object(face_swapper, "_uncover", uncover), \
                 patch.object(face_swapper, "_mask_noting", mask_noting), \
                 patch.object(face_swapper, "_swap_aligned_face", swap_aligned), \
                 patch.object(face_swapper, "_swap_tiles", swap_aligned), \
                 patch.object(face_swapper, "occlusion_alpha", lambda *_a: self.fail("the mask was made a second time")):
                out = face_swapper.swap_face(source, target, frame.copy())
            self.assertEqual(len(given), 1, (providers, boost))
            self.assertIs(given[0][0], completed)
            self.assertEqual(given[0][1], boost)                        # a close face: through the tiles, at their size
            M = self.align.estimate_norm(placed, size)
            self.assertEqual(len(masked), 1, (providers, boost))        # one mask pass, for where the face is drawn
            np.testing.assert_array_equal(masked[0][0], M)
            self.assertEqual(masked[0][1], size)
            np.testing.assert_array_equal(masked[0][2], placed)         # and noted with the placed points
            self.assertEqual((uncovered[-1], masked[0][3]), (live, live))   # in Live's memory or the files'
            back = cv2.invertAffineTransform(M)
            upper, lower = (back @ [size / 2, size * 0.3, 1]).astype(int), (back @ [size / 2, size * 0.8, 1]).astype(int)
            self.assertGreater(int(out[upper[1], upper[0], 0]), 200)    # swapped where the placed points put the face,
            self.assertEqual(int(out[lower[1], lower[0], 0]), 10)       # the covered part left as the camera has it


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
