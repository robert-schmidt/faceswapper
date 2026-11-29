"""Tests for the occlusion mask: the CoreML graph rewrite it relies on, the
paste-back gating, and the live preview holding the face through a detector
miss. No real model is loaded.
"""
import os
import queue
import sys
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
             patch.object(face_swapper, "occlusion_alpha", lambda *_: mask):
            out = face_swapper._fast_paste_back(frame.copy(), fake, fake, M)
        with patch.object(modules.globals, "occlusion_mask", False):
            plain = face_swapper._fast_paste_back(frame.copy(), fake, fake, M)

        self.assertTrue((out[40:160, 40:95] == 10).all())    # covered: untouched
        self.assertGreater(int(out[100, 120, 0]), 200)        # visible: swapped
        self.assertGreater(int(plain[100, 80, 0]), 200)       # mask off: swapped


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
        """Tight feather beside a finger, wide feather along the face contour."""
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
        self.assertLess(int(alpha[64, 22]), 128)             # just inside the contour: fading
        self.assertEqual(big.shape, (512, 512))              # enhancer-sized crop
        self.assertTrue((big[130:380, 244:268] == 0).all())


class OccluderAutoSelectTest(unittest.TestCase):
    def _loaded(self, pass_ms):
        loaded = []
        with patch.object(face_swapper, "_OCCLUDERS", None), \
             patch.object(face_swapper, "OCCLUDER_NAMES", []), \
             patch.object(face_swapper, "_load_occluder", lambda name: loaded.append(name) or name), \
             patch.object(face_swapper, "_occluder_pass_ms", lambda _session: pass_ms), \
             patch.object(face_swapper, "update_status", lambda *_: None):
            face_swapper.get_occluders()
        return loaded

    def test_fast_hardware_gets_the_second_model(self):
        self.assertEqual(self._loaded(1.5), ["xseg_2", "xseg_3"])

    def test_slow_hardware_keeps_one_model(self):
        self.assertEqual(self._loaded(6.0), ["xseg_2"])

    def test_a_missing_second_model_leaves_the_first_one_working(self):
        def load(name):
            if name == "xseg_3":
                raise FileNotFoundError(name)
            return name

        with patch.object(face_swapper, "_OCCLUDERS", None), \
             patch.object(face_swapper, "OCCLUDER_NAMES", []), \
             patch.object(face_swapper, "_load_occluder", load), \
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
             patch.object(modules.globals, "occlusion_mask", occlusion_mask), \
             patch.object(face_swapper, "_OCCLUDERS", occluders), \
             patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "many_faces", False), \
             patch.object(modules.globals, "mouth_mask", False), \
             patch.object(modules.globals, "live_async_swap", False), \
             patch.object(modules.globals, "virtual_camera", False), \
             patch.object(modules.globals, "source_path", "A"):
            # At 10 fps the detector runs on every frame.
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
