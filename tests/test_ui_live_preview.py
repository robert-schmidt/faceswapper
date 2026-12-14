"""Regression tests for live-preview teardown and source handling in modules.ui.

Runs the real widgets and worker threads under Qt's offscreen platform. No
model is ever loaded: face detection and the frame-processor list are stubbed,
so the tests exercise control flow only and stay fast.
"""
import itertools
import os
import queue
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import licensed  # noqa
import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _frame():
    return np.zeros((16, 16, 3), dtype=np.uint8)


class _StubCapture:
    """Stands in for VideoCapturer. read() is deliberately slow so that
    shutdown has to wait for a worker that is mid-operation."""

    read_delay = 0.3

    def __init__(self, device_index=0):
        self.actual_width = 16
        self.actual_height = 16
        self.actual_fps = 30.0
        self.released = False

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(self.read_delay)
        return True, _frame()

    def release(self):
        self.released = True


class CloseEventShutdownTest(unittest.TestCase):
    """A worker that outlives the grace period must still be joined.

    Parking it instead only defers Qt's fatal 'QThread: Destroyed while thread
    is still running' to interpreter exit.
    """

    def test_close_event_leaves_no_running_worker(self):
        modules.globals.source_path = None
        modules.globals.map_faces = False
        with patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "WORKER_SHUTDOWN_GRACE_MS", 50):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            time.sleep(0.2)
            window.close()

            for name in ("_capture_worker", "_processing_worker"):
                worker = getattr(window, name)
                self.assertTrue(
                    worker.isFinished(),
                    f"{name} was still running when closeEvent returned",
                )
            self.assertTrue(window._cap.released)
            self.assertFalse(
                hasattr(ui, "_STRAY_WORKERS"),
                "workers must be joined, not parked: a parked QThread is still "
                "destroyed at interpreter exit, which aborts the process",
            )

    def test_close_event_survives_failed_camera_start(self):
        """__init__ returns early when the camera will not open, so closeEvent
        runs against a half-built window."""
        class _DeadCapture(_StubCapture):
            def start(self, width=0, height=0, fps=0):
                return False

        with patch.object(ui, "VideoCapturer", _DeadCapture):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            window.close()  # must not raise AttributeError


class ShutdownExitCodeTest(unittest.TestCase):
    """The end-to-end property: a worker that outlives the grace period must
    not take the process down on the way out."""

    CHILD = r"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, {root!r})
sys.path.insert(0, os.path.join({root!r}, "tests"))
import licensed  # noqa
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import modules.globals, modules.ui as ui

class Slow:
    def __init__(self, i=0):
        self.actual_width = 16; self.actual_height = 16; self.actual_fps = 30.0
    def start(self, *a, **k): return True
    def read(self):
        time.sleep(0.4)
        return True, np.zeros((16, 16, 3), dtype=np.uint8)
    def release(self): pass

ui.VideoCapturer = Slow
ui.get_frame_processors_modules = lambda *_: []
ui.detect_one_face_fast = lambda *_: None
ui.detect_many_faces_fast = lambda *_: None
ui.WORKER_SHUTDOWN_GRACE_MS = 50
modules.globals.source_path = None
modules.globals.map_faces = False

app = QApplication([])
win = ui.WebcamPreviewWindow(0)
win.show()
def finish():
    win.close()
    app.quit()
QTimer.singleShot(300, finish)
app.exec()
"""

    def test_process_exits_cleanly(self):
        import subprocess
        import tempfile
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(self.CHILD.format(root=root))
            child = handle.name
        self.addCleanup(lambda: os.path.exists(child) and os.remove(child))

        result = subprocess.run(
            [sys.executable, child], capture_output=True, text=True, timeout=120
        )
        output = result.stdout + result.stderr
        self.assertNotIn("QThread: Destroyed", output, output[-2000:])
        self.assertEqual(result.returncode, 0, output[-2000:])


class SourceReloadTest(unittest.TestCase):
    """Picking an unreadable source must not disable swapping for a source
    that does work: A -> unreadable B -> A has to reload A."""

    def test_clearing_source_stops_swaps_and_same_path_reloads(self):
        for async_enabled in (False, True):
            with self.subTest(async_enabled=async_enabled):
                sources = []
                loaded = []
                calls = []

                def load_source(_path):
                    source = object()
                    loaded.append(source)
                    return source

                def record_swap(source, _target, frame):
                    sources.append(source)
                    return frame

                class _Async:
                    swap = staticmethod(record_swap)

                    def clear(self):
                        calls.append("clear")

                    def close(self):
                        calls.append("close")

                class _Swapper:
                    NAME = "DLC.FACE-SWAPPER"
                    AsyncLiveSwapper = _Async
                    swap_face = staticmethod(record_swap)

                    @staticmethod
                    def apply_post_processing(frame, _bboxes):
                        return frame

                capture_q = queue.Queue(maxsize=2)
                processed_q = queue.Queue(maxsize=2)
                stop = threading.Event()

                def feed():
                    capture_q.put(_frame(), timeout=5)
                    processed_q.get(timeout=5)

                with patch.multiple(
                    modules.globals, map_faces=False, many_faces=False,
                    mouth_mask=False, source_path="A", source_paths=[], live_async_swap=async_enabled,
                ), patch.object(ui, "get_source_face", load_source), \
                     patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
                     patch.object(ui, "detect_one_face_fast", lambda *_: object()):
                    worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
                    worker.start()
                    try:
                        feed()
                        self.assertIs(sources[-1], loaded[0])

                        modules.globals.source_path = None
                        feed()
                        feed()
                        self.assertEqual(sources[-2:], [None, None])
                        if async_enabled:
                            self.assertIn("clear", calls)

                        modules.globals.source_path = "A"
                        feed()
                        self.assertEqual(len(loaded), 2)
                        self.assertIs(sources[-1], loaded[1])
                        self.assertIsNot(loaded[0], loaded[1])
                    finally:
                        stop.set()
                        worker.wait(5000)

    def test_switching_back_to_a_working_source_reloads_it(self):
        reads = []
        lock = threading.Lock()

        def fake_source_face(path):
            with lock:
                reads.append(path)
            return None if path == "B" else object()

        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()

        modules.globals.map_faces = False
        modules.globals.source_path = "A"

        def count(path):
            with lock:
                return reads.count(path)

        def feed_until(predicate, timeout=5.0):
            deadline = time.time() + timeout
            while time.time() < deadline:
                try:
                    capture_q.put_nowait(_frame())
                except queue.Full:
                    try:
                        processed_q.get_nowait()
                    except queue.Empty:
                        pass
                if predicate():
                    return True
                time.sleep(0.01)
            return False

        with patch.object(ui, "get_source_face", fake_source_face), \
             patch.object(modules.globals, "source_paths", []), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                self.assertTrue(feed_until(lambda: count("A") >= 1), "A never loaded")
                modules.globals.source_path = "B"
                self.assertTrue(feed_until(lambda: count("B") >= 1), "B never tried")
                modules.globals.source_path = "A"
                self.assertTrue(
                    feed_until(lambda: count("A") >= 2),
                    "A was not reloaded after an unreadable source; the cached "
                    "path kept swapping disabled",
                )
            finally:
                stop.set()
                worker.wait(5000)


class RandomFaceDownloadTest(unittest.TestCase):
    """A failed fetch must not damage the image already in use."""

    class _Label:
        def setPixmap(self, _pixmap): pass
        def setText(self, _text): pass

    class _Response:
        def __init__(self, content, content_type="image/jpeg"):
            self.content = content
            self.headers = {"content-type": content_type}

        def raise_for_status(self):
            return None

    def _good_jpeg(self):
        import cv2
        ok, buf = cv2.imencode(".jpg", np.full((32, 32, 3), 128, dtype=np.uint8))
        self.assertTrue(ok)
        return buf.tobytes()

    def test_failed_download_leaves_previous_image_intact(self):
        import tempfile
        target = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
        staging = f"{target}.part"
        good = self._good_jpeg()
        with open(target, "wb") as handle:
            handle.write(good)
        self.addCleanup(lambda: os.path.exists(target) and os.remove(target))
        modules.globals.source_path = target

        stub = type("Stub", (), {"source_label": self._Label()})()
        # Claims to be an image, but the bytes do not decode.
        bad = self._Response(b"<!DOCTYPE html><html>not an image</html>")
        with patch.object(ui.requests, "get", lambda *_a, **_kw: bad):
            ui.MainWindow._on_random_face(stub)

        with open(target, "rb") as handle:
            self.assertEqual(handle.read(), good, "the image in use was overwritten")
        self.assertEqual(modules.globals.source_path, target)
        self.assertFalse(os.path.exists(staging), "staging file was left behind")

    def test_successful_download_replaces_the_image(self):
        import tempfile
        target = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
        self.addCleanup(lambda: os.path.exists(target) and os.remove(target))
        fresh = self._good_jpeg()

        stub = type("Stub", (), {"source_label": self._Label()})()
        with patch.object(ui.requests, "get", lambda *_a, **_kw: self._Response(fresh)):
            ui.MainWindow._on_random_face(stub)

        self.assertEqual(modules.globals.source_path, target)
        with open(target, "rb") as handle:
            self.assertEqual(handle.read(), fresh)


class AsyncSwapWorkerTest(unittest.TestCase):
    """With async swap on, the worker swaps through AsyncLiveSwapper, keeps
    its result over a short detector miss but drops it once the face is gone
    or map-faces takes over, and stops it when the preview ends."""

    def test_worker_drives_the_async_swapper(self):
        calls = []

        class _Async:
            def __init__(self):
                calls.append("init")

            def swap(self, _source, _target, frame):
                calls.append("swap")
                return frame

            def clear(self):
                calls.append("clear")

            def close(self):
                calls.append("close")

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"
            AsyncLiveSwapper = _Async

            @staticmethod
            def swap_face(_source, _target, frame):
                calls.append("sync")
                return frame

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

            @staticmethod
            def process_frame_v2(frame):
                return frame

        face = object()
        # A one-frame miss, then a miss longer than the grace period.
        detections = iter([face, None, face] + [None] * 4 + [face])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = True
        self.addCleanup(setattr, modules.globals, "live_async_swap", "auto")  # the default
        self.addCleanup(setattr, modules.globals, "map_faces", False)

        def feed(after=0.0):
            capture_q.put(_frame(), timeout=5)
            processed_q.get(timeout=5)
            time.sleep(after)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch.object(ui, "_look_now", lambda *_: True), \
             patch.object(modules.globals, "occlusion_mask", False), \
             patch.object(ui, "ASYNC_SWAP_FACE_LOSS_GRACE_S", 0.2):
            # The detector runs on every frame (_look_now).
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
            worker.start()
            try:
                for _ in range(3):  # face, short miss, face
                    feed()
                for _ in range(4):  # a 0.3 s miss
                    feed(after=0.1)
                feed()  # face
                modules.globals.map_faces = True
                feed()
            finally:
                stop.set()
                worker.wait(5000)

        # clear() repeats while its condition holds; collapse the repeats.
        steps = [step for step, _ in itertools.groupby(calls)]
        self.assertEqual(steps, ["init", "swap", "clear", "swap", "clear", "close"])
        # The short miss sat between the first two swaps without a clear.
        self.assertEqual(calls[:3], ["init", "swap", "swap"])

    def test_map_faces_drops_the_cached_target(self):
        """After map-faces, single-face swapping waits for a fresh detection
        instead of cropping where the face was before."""
        swapped = []

        class _Async:
            def swap(self, _source, target, frame):
                swapped.append(target)
                return frame

            def clear(self):
                pass

            def close(self):
                pass

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"
            AsyncLiveSwapper = _Async

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

            @staticmethod
            def process_frame_v2(frame):
                return frame

        detections = iter(["A", "B"])
        capture_q = queue.Queue(maxsize=2)
        processed_q = queue.Queue(maxsize=2)
        stop = threading.Event()
        modules.globals.map_faces = False
        modules.globals.many_faces = False
        modules.globals.mouth_mask = False
        modules.globals.source_path = "A"
        modules.globals.live_async_swap = True
        self.addCleanup(setattr, modules.globals, "live_async_swap", "auto")  # the default
        self.addCleanup(setattr, modules.globals, "map_faces", False)

        def feed(map_faces=False):
            modules.globals.map_faces = map_faces
            capture_q.put(_frame(), timeout=5)
            processed_q.get(timeout=5)

        with patch.object(ui, "imread_unicode", lambda *_a, **_kw: _frame()), \
             patch.object(ui, "get_one_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections)), \
             patch.object(ui, "_look_now", lambda have_face, *_: not have_face), \
             patch.object(ui, "update_status", lambda *_: None):
            # The detector runs only while no face is held (_look_now).
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                for _ in range(4):  # "A" is found in the 1st and kept
                    feed()
                feed(map_faces=True)
                feed()  # "A" is stale: looked for again, "B"
                feed()
            finally:
                stop.set()
                worker.wait(5000)

        self.assertEqual(swapped, ["A", "A", "A", "A", "B", "B"])


class LivePaceTest(unittest.TestCase):
    """Where the swap is drawn follows the camera's clock, not a frame count."""

    def test_the_face_is_looked_for_by_time(self):
        # Every 2nd frame at 30 fps and every 5th at 60, counted in processed
        # frames, drew the swap up to a second behind on a slow machine.
        self.assertTrue(ui._look_now(False, False, 0.0))   # no face yet: at once
        self.assertTrue(ui._look_now(True, True, 0.0))     # ahead of the camera: it costs nothing
        self.assertFalse(ui._look_now(True, False, ui.DETECT_EVERY_S / 2))
        self.assertTrue(ui._look_now(True, False, ui.DETECT_EVERY_S))
        self.assertTrue(ui._look_now(True, False, 1.0))    # 1 fps: every frame

    def _face(self, x, **more):
        from insightface.app.common import Face
        kps = np.float32([[x, 50], [x + 40, 50], [x + 20, 70], [x + 5, 90], [x + 35, 90]])
        return Face(bbox=np.float32([x - 20, 20, x + 60, 110]), kps=kps, det_score=0.9, **more)

    def test_a_moving_face_is_carried_on(self):
        before, face = self._face(100), self._face(110, landmark_2d_106=np.zeros((106, 2), np.float32))
        carried = ui._carried_on(face, (before.kps, 1.00), 1.04, 1.06)  # 10 px in 40 ms, 20 ms on
        np.testing.assert_allclose(carried.kps, self._face(115).kps, atol=1e-4)
        np.testing.assert_allclose(carried.bbox, face.bbox + [5, 0, 5, 0], atol=1e-4)
        np.testing.assert_allclose(carried.landmark_2d_106, np.full((106, 2), [5, 0]), atol=1e-4)
        np.testing.assert_array_equal(face.kps, self._face(110).kps)  # the detection itself is untouched

    def test_a_face_is_not_carried_on_a_guess(self):
        before, face = self._face(100), self._face(110)
        self.assertIs(ui._carried_on(face, None, 1.04, 1.06), face)                  # first look
        self.assertIs(ui._carried_on(face, (None, 1.0), 1.04, 1.06), face)           # nothing before it
        self.assertIs(ui._carried_on(face, (before.kps, 0.5), 1.04, 1.06), face)     # the look before is old
        self.assertIs(ui._carried_on(face, (before.kps, 1.0), 1.04, 1.5), face)      # too far ahead
        self.assertIs(ui._carried_on(face, (self._face(300).kps, 1.0), 1.04, 1.06), face)  # another face
        self.assertEqual(ui._carried_on("A", ("B", 1.0), 1.04, 1.06), "A")           # not a detection

    def test_frames_come_with_their_camera_time(self):
        class Camera:
            reads = iter([(True, _frame())])

            def read(self):
                return next(self.reads, (False, None))

        capture_q, stop = queue.Queue(maxsize=1), threading.Event()
        before = time.perf_counter()  # the clock that is fine-grained on every Windows Python
        with patch.object(ui, "CAMERA_SILENCE_S", 0.05), patch.object(ui, "update_status", lambda *_: None):
            worker = ui._CaptureWorker(Camera(), capture_q, stop)
            worker.start()
            self.assertTrue(worker.wait(5000))
        frame, shot_at = capture_q.get_nowait()
        self.assertEqual(frame.shape, _frame().shape)
        self.assertTrue(before <= shot_at <= time.perf_counter())

    def test_live_looks_by_camera_time_and_carries_the_face_between_looks(self):
        # The rules above as the worker applies them. With the look frozen at
        # the first find, or the face never carried, every other test passed.
        found = iter([self._face(100), self._face(110)])
        ages, drawn_at = [], []

        def look_now(_have_face, _ahead, age):
            ages.append(round(age, 3))
            return len(ages) <= 2

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"

            @staticmethod
            def swap_face(_source, target, frame):
                drawn_at.append(float(target.kps[0][0]))
                return frame

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

        capture_q, processed_q, stop = queue.Queue(maxsize=1), queue.Queue(maxsize=2), threading.Event()
        with patch.multiple(modules.globals, map_faces=False, many_faces=False, mouth_mask=False,
                            source_path="A", source_paths=[], live_async_swap=False,
                            occlusion_mask=False, virtual_camera=False), \
             patch.object(ui, "get_source_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(found)), \
             patch.object(ui, "_look_now", look_now), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                for shot_at in (10.00, 10.04, 10.06):  # camera times, as _CaptureWorker stamps them
                    capture_q.put((_frame(), shot_at), timeout=5)
                    processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)
        self.assertEqual(ages[1:], [0.04, 0.02])  # since the last look, by the camera's clock
        np.testing.assert_allclose(drawn_at, [100, 110, 115], atol=1e-3)  # 10 px in 40 ms, 20 ms on

    def _modes(self, setting, slow_model):
        """How each of 6 frames was swapped: "sync" or "async"."""
        from modules.processors.frame import face_swapper
        how = []

        class _Async:
            def swap(self, _source, _target, frame):
                how.append("async")
                return frame

            def clear(self):
                pass

            def close(self):
                pass

        class _Swapper:
            NAME = "DLC.FACE-SWAPPER"
            AsyncLiveSwapper = _Async

            @staticmethod
            def swap_face(_source, _target, frame):
                how.append("sync")
                return frame

            @staticmethod
            def apply_post_processing(frame, _bboxes):
                return frame

        capture_q, processed_q, stop = queue.Queue(maxsize=1), queue.Queue(maxsize=2), threading.Event()
        with patch.multiple(modules.globals, map_faces=False, many_faces=False, mouth_mask=False,
                            source_path="A", source_paths=[], live_async_swap=setting,
                            occlusion_mask=False, virtual_camera=False), \
             patch.object(face_swapper, "live_needs_smooth", lambda: slow_model), \
             patch.object(ui, "get_source_face", lambda *_: object()), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [_Swapper]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: object()), \
             patch.object(ui, "update_status", lambda *_: None):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 30.0)
            worker.start()
            try:
                for _ in range(6):
                    capture_q.put(_frame(), timeout=5)
                    processed_q.get(timeout=5)
            finally:
                stop.set()
                worker.wait(5000)
        return how

    def test_smooth_mode_follows_the_setting_and_on_automatic_the_model_s_speed(self):
        self.assertEqual(self._modes("auto", slow_model=True), ["async"] * 6)   # from the first frame
        self.assertEqual(self._modes("auto", slow_model=False), ["sync"] * 6)   # every frame its own swap
        self.assertEqual(self._modes(False, slow_model=True), ["sync"] * 6)     # Off: never, however slow
        self.assertEqual(self._modes(True, slow_model=False), ["async"] * 6)    # Always on

    def test_the_preview_is_drawn_in_the_screen_s_own_pixels(self):
        # Sized in points, a Retina or 150%-scaled screen showed the picture
        # stretched to twice the pixels: a soft preview of a sharp output.
        with patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None):
            window = ui.WebcamPreviewWindow(0)
            self.addCleanup(window.deleteLater)
            try:
                window._timer.stop()
                window.resize(320, 180)
                window._processed_queue.queue.clear()
                window._processed_queue.put(np.zeros((720, 1280, 3), np.uint8))
                drawn, pixmap, label = [], Mock(), Mock()
                with patch.object(window, "devicePixelRatioF", lambda: 2.0), \
                     patch.object(window, "_image_label", label), \
                     patch.object(ui, "_bgr_to_qpixmap", lambda image: drawn.append(image.shape[:2]) or pixmap):
                    window._tick()
                self.assertEqual(drawn, [(360, 640)])  # 320 x 180 points, 2 pixels to the point
                pixmap.setDevicePixelRatio.assert_called_once_with(2.0)
                label.setPixmap.assert_called_once_with(pixmap)
            finally:
                window.close()


if __name__ == "__main__":
    unittest.main()
