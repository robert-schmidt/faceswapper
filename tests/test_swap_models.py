"""Tests for the 256-px swap models: what they are fed, and when the app picks
one over inswapper_128. No real model is loaded.
"""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from insightface.utils import face_align  # noqa: E402

import licensed  # noqa
import modules.processors.frame.face_swapper as face_swapper  # noqa: E402


class _EchoSession:
    """Returns the target it was given, so the round trip can be checked."""

    def __init__(self):
        self.feeds = []

    def run(self, _names, feed):
        self.feeds.append(feed)
        return [feed["target"]]


class Swapper256InputsTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(0).integers(0, 256, (300, 300, 3), dtype=np.uint8)
        self.kps = np.float32(face_align.arcface_dst + [30, 30])
        raw = np.arange(1, 513, dtype=np.float32)
        self.source = SimpleNamespace(embedding=raw, normed_embedding=raw / np.linalg.norm(raw))

    def swap(self, name):
        session = _EchoSession()
        fake, M = face_swapper._Swapper256(name, session).get(self.frame, SimpleNamespace(kps=self.kps), self.source)
        aimg, expected_M = face_align.norm_crop2(self.frame, self.kps, 256)
        np.testing.assert_array_equal(M, expected_M)                     # same alignment the mask uses
        self.assertLessEqual(int(np.abs(fake.astype(int) - aimg).max()), 1)  # BGR in, BGR out, no shift
        return session.feeds[0], aimg[:, :, 2] / 255.0  # the model's first channel is red

    def test_hyperswap_gets_minus_one_to_one_and_the_normalised_embedding(self):
        feed, red = self.swap("hyperswap_1a_256")
        self.assertEqual(feed["target"].shape, (1, 3, 256, 256))
        np.testing.assert_allclose(feed["target"][0, 0], red * 2 - 1, atol=1e-6)
        np.testing.assert_allclose(feed["source"][0], self.source.normed_embedding)

    def test_alphaface_gets_zero_to_one_and_the_raw_embedding(self):
        feed, red = self.swap("alphaface_256")
        np.testing.assert_allclose(feed["target"][0, 0], red, atol=1e-6)
        np.testing.assert_allclose(feed["source"][0], self.source.embedding)

    def test_async_swap_goes_to_the_256_model(self):
        swapper = face_swapper._Swapper256("hyperswap_1a_256", _EchoSession())
        aimg, _ = face_align.norm_crop2(self.frame, self.kps, 256)
        with patch.object(face_swapper.modules.globals, "execution_providers", ["CPUExecutionProvider"]):
            fake = face_swapper._swap_aligned_face(swapper, self.source, aimg)
        self.assertLessEqual(int(np.abs(fake.astype(int) - aimg).max()), 1)

    def test_the_edge_feather_is_as_wide_in_the_frame_at_256(self):
        small = face_swapper._get_soft_alpha(128).astype(int)
        big = cv2.resize(face_swapper._get_soft_alpha(256), (128, 128), interpolation=cv2.INTER_AREA)
        self.assertLessEqual(int(np.abs(big.astype(int) - small).max()), 16)  # a fixed blur gave 106


class ChoiceTest(unittest.TestCase):
    def choose(self, asked, ms, base, loads=True):
        inswapper = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CoreMLExecutionProvider"]))
        candidate = face_swapper._Swapper256("hyperswap_1a_256", SimpleNamespace(get_providers=lambda: ["CoreMLExecutionProvider"]))
        with patch.object(face_swapper, "SWAPPER_NAME", asked), \
             patch.object(face_swapper.modules.globals, "swap_model", "auto"), \
             patch.object(face_swapper, "_ensure_swapper_256", side_effect=AssertionError("downloaded while loading")), \
             patch.object(face_swapper, "_session_pass_ms", lambda s: ms if s is candidate.session else base), \
             patch.object(face_swapper, "_load_swapper_256",
                          (lambda _n: candidate) if loads else (lambda _n: (_ for _ in ()).throw(ValueError("bad file")))):
            model, said = face_swapper._prefer_256(inswapper, face_swapper._wanted_model())
        self.assertIn("Face swap model: " + ((asked or "hyperswap_1a_256") if model is candidate else "inswapper_128"), said)
        return model is candidate

    def test_auto_is_inswapper_128_and_loads_no_other_model(self):
        inswapper = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]))
        with patch.object(face_swapper, "_load_swapper_256", side_effect=AssertionError("loaded")), \
             patch.object(face_swapper, "SWAP_BOOST", ""), \
             patch.object(face_swapper, "_session_pass_ms", lambda _session: 3.2):
            model, said = face_swapper._prefer_256(inswapper, "")
        self.assertEqual((model, said), (inswapper, "Face swap model: inswapper_128 on CUDAExecutionProvider (3 ms per pass)."))

    def test_a_named_model_is_used_and_inswapper_128_skips_the_other(self):
        self.assertTrue(self.choose("alphaface_256", ms=200, base=31))
        self.assertFalse(self.choose("inswapper_128", ms=1, base=31))

    def test_a_model_that_fails_to_load_leaves_inswapper(self):
        self.assertFalse(self.choose("hyperswap_1a_256", ms=1, base=31, loads=False))

    def test_the_model_is_set_once_and_announced_outside_the_lock(self):
        inswapper = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
        candidate, during, said = object(), [], []

        def prefer(model, wanted):
            during.append(face_swapper.FACE_SWAPPER)  # what lock-free readers see meanwhile
            return candidate, "Face swap model: x"
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(face_swapper, "models_dir", folder), \
             patch.object(face_swapper, "FACE_SWAPPER", None), \
             patch.object(face_swapper, "IS_APPLE_SILICON", False), \
             patch.object(face_swapper, "_HAS_TORCH_CUDA", False), \
             patch.object(face_swapper.modules.globals, "execution_providers", ["CPUExecutionProvider"]), \
             patch.object(face_swapper.insightface.model_zoo, "get_model", lambda *_a, **_kw: inswapper), \
             patch.object(face_swapper, "_prefer_256", prefer), \
             patch.object(face_swapper, "update_status",
                          lambda text, *_: said.append((text, face_swapper.THREAD_LOCK.locked()))):
            open(os.path.join(folder, "inswapper_128.onnx"), "wb").close()
            self.assertIs(face_swapper.get_face_swapper(), candidate)
        self.assertEqual(during, [None])
        self.assertEqual(said[-1], ("Face swap model: x", False))
        # Every message, not only the last: one said under the lock hung the app
        # when a second Live click came in while the models loaded.
        self.assertEqual([text for text, locked in said if locked], [])


if __name__ == "__main__":
    unittest.main()
