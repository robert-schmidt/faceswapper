"""Regression tests for failures first reported for Windows and NVIDIA setups:
hangs and silent failures that look like the app being stuck.

Runs offscreen; no model is loaded.
"""
import os
import sys
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import licensed  # noqa

_HOME = os.getcwd()
_FOLDER = None


def setUpModule():
    # The window reads and writes switch_states.json in the working folder:
    # not the user's saved settings, in either direction.
    import tempfile
    global _FOLDER
    _FOLDER = tempfile.TemporaryDirectory()
    os.chdir(_FOLDER.name)


def tearDownModule():
    os.chdir(_HOME)
    _FOLDER.cleanup()


class RunExitCodeTest(unittest.TestCase):
    def test_failed_start_up_check_exits_with_1(self):
        # run-cuda.bat pauses only on a non-zero exit code.
        import modules.core as core
        with patch.object(core, "parse_args"), patch.object(core, "pre_check", return_value=False), \
             patch.object(core.ui, "load_switch_states"):
            with self.assertRaises(SystemExit) as raised:
                core.run()
        self.assertEqual(raised.exception.code, 1)


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class StatusDoesNotRunClicksTest(unittest.TestCase):
    def test_status_on_the_ui_thread_keeps_clicks_for_later(self):
        # A click run from inside update_status re-entered the Live loader,
        # which waited for a lock the same thread held: the app hung for good.
        from unittest.mock import Mock
        from PySide6.QtCore import QEventLoop, QThread
        import modules.ui as ui
        _app()
        fake = Mock()
        fake.thread.return_value = QThread.currentThread()
        with patch.object(ui, "_APP", fake):
            ui.update_status("Loading")
        fake.processEvents.assert_called_once_with(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)


class LiveClickWhileLiveTest(unittest.TestCase):
    def test_live_on_the_same_camera_shows_the_open_window(self):
        from unittest.mock import Mock
        import modules.ui as ui
        _app()
        main = ui.MainWindow(lambda: None, lambda *a, **k: None)
        import modules.globals
        main._camera_indices = [0]
        open_preview = Mock(isVisible=lambda: True, camera_index=0, cloud_model="",
                            resolution=tuple(modules.globals.capture_resolution))
        main.cb_camera.clear(); main.cb_camera.addItem("Camera 0")
        with patch.object(ui, "_WEBCAM_PREVIEW", open_preview), \
             patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "cloud_model", ""), \
             patch.object(ui, "_open_webcam_preview", side_effect=AssertionError("restarted Live")):
            main._on_live()
        open_preview.raise_.assert_called_once()
        main.deleteLater()

    def test_a_new_resolution_restarts_live_and_says_what_runs(self):
        # The guard above kept Live on the old size; and with the models loaded
        # before the window, the status line no longer said which model runs where.
        from unittest.mock import Mock
        import modules.globals
        import modules.ui as ui
        from modules import face_analyser
        from modules.processors.frame import face_swapper
        _app()
        main = ui.MainWindow(lambda: None, lambda *a, **k: None)
        main._camera_indices = [0]
        main.cb_camera.clear(); main.cb_camera.addItem("Camera 0")
        open_preview = Mock(isVisible=lambda: True, camera_index=0, resolution=(640, 480))
        said, opened = [], []
        notes = {"swap": "Face swap model: hyperswap_1a_256 on CUDAExecutionProvider", "mask": "Occlusion mask: xseg_2"}
        with patch.object(ui, "_WEBCAM_PREVIEW", open_preview), \
             patch.object(modules.globals, "capture_resolution", (1280, 720)), \
             patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "occlusion_mask", True), \
             patch.object(modules.globals, "source_path", "face.png"), \
             patch.object(face_analyser, "get_face_analyser"), \
             patch.object(face_swapper, "get_face_swapper", return_value=object()), \
             patch.object(face_swapper, "get_occluders"), \
             patch.object(face_swapper, "STATUS_NOTES", notes), \
             patch.object(ui, "update_status", said.append), \
             patch.object(ui, "_open_webcam_preview", opened.append):
            main._on_live()
        self.assertEqual(opened, [0])
        # In its own line: the status line is overwritten at once ("Virtual camera on").
        self.assertEqual(main._hardware_label.text(), "This computer: " + notes["swap"] + " | " + notes["mask"])
        self.assertIn("webcam is on", said[-1])
        main.deleteLater()

    def test_a_swap_on_the_processor_is_said_in_the_window(self):
        # "CUDA did not start" went to the console only: a tester on the
        # processor saw 5 frames a second and nothing that said why.
        import modules.ui as ui
        from modules.processors.frame import face_swapper
        notes = {"swap": "Face swap model: inswapper_128 on CPUExecutionProvider."}
        with patch.object(face_swapper, "STATUS_NOTES", notes):
            self.assertIn("No graphics card is in use", ui.hardware_line())
        with patch.object(face_swapper, "STATUS_NOTES", {}):
            self.assertEqual(ui.hardware_line(), "")  # nothing loaded yet: nothing claimed



class FaceDetectionModelsTest(unittest.TestCase):
    def test_start_up_stops_with_a_message_when_buffalo_l_cannot_be_fetched(self):
        # They were fetched on the first Live click, on the UI thread, with
        # progress only in the console.
        from modules import model_downloader
        from modules.processors.frame import face_swapper
        said = []
        with patch.object(model_downloader, "ensure_any", return_value="inswapper_128.onnx"), \
             patch.object(model_downloader, "ensure_insightface_pack", return_value=False), \
             patch.object(face_swapper, "update_status", lambda text, *_: said.append(text)):
            self.assertFalse(face_swapper.pre_check())
        self.assertIn("buffalo_l", said[-1])

    def test_an_incomplete_pack_is_an_error_not_a_broken_analyser(self):
        # insightface skips a pack whose folder exists, then fails with a bare
        # AssertionError, or without the recognition model swaps nothing.
        import insightface
        from modules import face_analyser, model_downloader
        with patch.object(model_downloader, "ensure_insightface_pack", return_value=False), \
             patch.object(face_analyser, "FACE_ANALYSER", None), \
             patch.object(insightface.app, "FaceAnalysis", side_effect=AssertionError("built anyway")):
            with self.assertRaisesRegex(RuntimeError, "buffalo_l"):
                face_analyser.get_face_analyser()

    def test_live_says_why_it_could_not_start(self):
        import modules.globals
        import modules.ui as ui
        from modules import face_analyser
        _app()
        main = ui.MainWindow(lambda: None, lambda *a, **k: None)
        main._camera_indices = [0]
        main.cb_camera.clear(); main.cb_camera.addItem("Camera 0")
        said = []
        with patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "source_path", "face.jpg"), \
             patch.object(face_analyser, "get_face_analyser", side_effect=RuntimeError("no models")), \
             patch.object(ui, "update_status", said.append), \
             patch.object(ui, "_open_webcam_preview", side_effect=AssertionError("opened anyway")):
            main._on_live()
        self.assertEqual(said[-1], "The webcam could not start: no models")
        main.deleteLater()


class LiveKeepsGoingTest(unittest.TestCase):
    def test_gfpgan_that_cannot_load_skips_itself_and_says_so_once(self):
        import numpy as np
        from modules.processors.frame import face_enhancer
        frame, said = np.zeros((8, 8, 3), np.uint8), []
        with patch.object(face_enhancer, "get_face_enhancer", side_effect=RuntimeError("no model")), \
             patch.object(face_enhancer, "_REPORTED_LOAD_ERROR", None), \
             patch.object(face_enhancer, "update_status", lambda text, *_: said.append(text)):
            self.assertIs(face_enhancer.enhance_face(frame), frame)
            self.assertIs(face_enhancer.enhance_face(frame), frame)
        self.assertEqual(said, ["GFPGAN is off: no model"])

    def test_a_failing_step_does_not_freeze_the_preview(self):
        # The exception used to end the worker thread: the preview and the
        # virtual camera kept their last frame and the status line said nothing.
        import queue
        import threading
        import numpy as np
        import modules.globals
        import modules.ui as ui
        _app()

        class Broken:
            NAME = "DLC.SOMETHING"

            @staticmethod
            def process_frame(_source, _frame):
                raise RuntimeError("model gone")

        capture_q, processed_q, stop, said = queue.Queue(2), queue.Queue(2), threading.Event(), []
        with patch.object(modules.globals, "map_faces", False), \
             patch.object(modules.globals, "source_path", None), \
             patch.object(modules.globals, "virtual_camera", False), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: [Broken]), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "update_status", said.append), \
             patch("traceback.print_exc"):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, 10.0)
            worker.start()
            try:
                for i in range(3):
                    frame = np.full((8, 8, 3), i, np.uint8)
                    capture_q.put(frame, timeout=5)
                    self.assertEqual(int(processed_q.get(timeout=5)[0, 0, 0]), i)
            finally:
                stop.set()
                worker.wait(5000)
        self.assertEqual(len([s for s in said if "model gone" in s]), 1)


class EnhancerDownloadTest(unittest.TestCase):
    def test_a_failed_download_is_not_retried_on_every_frame(self):
        # Each retry blocked the Live worker for the length of a download.
        import numpy as np
        from modules.processors.frame import face_enhancer_gpen256 as gpen
        frame, tries, said = np.zeros((8, 8, 3), np.uint8), [], []
        from modules import model_downloader
        with patch.object(gpen, "ENHANCER", None), patch.object(gpen, "_FAILED_AT", None), \
             patch.object(gpen, "_REPORTED_ERROR", None), \
             patch.object(model_downloader, "is_present", lambda *_a, **_kw: False), \
             patch.object(gpen, "_obtain_model", lambda: tries.append(1)), \
             patch.object(gpen, "update_status", lambda text, *_: said.append(text)):
            for _ in range(3):
                self.assertIs(gpen.enhance_face(frame, object()), frame)
        self.assertEqual(len(tries), 1)
        self.assertTrue(any("GPEN-BFR-256.onnx" in text and "MB" in text for text in said), said)
        self.assertEqual(len([text for text in said if " is off: " in text]), 1)

    def test_a_cut_off_mirror_download_leaves_no_model_file(self):
        import io
        import tempfile
        from modules import utilities

        class Response(io.BytesIO):
            headers = {"Content-Length": "100"}

        with tempfile.TemporaryDirectory() as folder:
            with patch("urllib.request.urlopen", lambda *_a, **kw: Response(b"x" * 10)):
                with self.assertRaises(OSError):
                    utilities.conditional_download(folder, ["https://example.com/m.onnx"])
            self.assertEqual(os.listdir(folder), [])
            with patch("urllib.request.urlopen", lambda *_a, **kw: Response(b"x" * 100)):
                utilities.conditional_download(folder, ["https://example.com/m.onnx"])
            self.assertEqual(os.listdir(folder), ["m.onnx"])


class DownloadCertificatesTest(unittest.TestCase):
    def test_downloads_trust_the_system_store_and_certifi(self):
        # With certifi alone, antivirus HTTPS scanning or a company proxy
        # (root only in the Windows store) made every model download fail.
        import ssl
        from modules import model_downloader
        with patch.object(ssl.SSLContext, "load_default_certs", autospec=True) as system_store:
            context = model_downloader._ssl_context()
        system_store.assert_called_once()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 50)  # certifi's bundle


class CameraFailureTest(unittest.TestCase):
    def _run_capture(self, reads, silence_s=0.3):
        import queue
        import threading
        import modules.ui as ui
        _app()

        class Camera:
            def read(self):
                return next(reads, (False, None))

        capture_q, stop, said = queue.Queue(10), threading.Event(), []
        with patch.object(ui, "CAMERA_SILENCE_S", silence_s), patch.object(ui, "update_status", said.append):
            worker = ui._CaptureWorker(Camera(), capture_q, stop)
            worker.start()
            self.assertTrue(worker.wait(5000))
        return capture_q.qsize(), stop.is_set(), said

    def test_a_failed_read_does_not_end_live(self):
        import numpy as np
        frame = np.zeros((4, 4, 3), np.uint8)
        reads = iter([(False, None), (True, frame), (False, None), (True, frame)])
        frames, stopped, said = self._run_capture(reads)
        self.assertEqual(frames, 2)  # both pictures got through the misses
        self.assertTrue(stopped)  # ...and the silence after them ended it
        self.assertIn("camera stopped sending pictures", said[-1])

    def test_a_camera_that_is_gone_is_reported(self):
        import modules.ui as ui
        _app()
        said = []
        with patch.object(ui, "VideoCapturer", side_effect=ValueError("Invalid device index 1")), \
             patch.object(ui, "update_status", said.append):
            window = ui.WebcamPreviewWindow(1)
            window.close()
        self.assertIn("Camera not found", said[-1])

    def test_a_camera_that_opens_but_sends_nothing_does_not_start(self):
        from unittest.mock import Mock
        from modules import video_capture
        silent = Mock(isOpened=lambda: True, read=lambda: (False, None), get=lambda *_: 30.0)
        with patch.object(video_capture.platform, "system", return_value="Darwin"), \
             patch.object(video_capture.cv2, "VideoCapture", return_value=silent), \
             patch.object(video_capture.time, "sleep"), \
             patch.object(video_capture.time, "monotonic", side_effect=[0.0, 1.0, 3.0]):
            self.assertFalse(video_capture.VideoCapturer(0).start())


class NvidiaDriverTest(unittest.TestCase):
    PROVIDERS = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_without_the_driver_cuda_is_neither_claimed_nor_the_default(self):
        # onnxruntime-gpu lists CUDA on every PC; the banner said "CUDA (NVIDIA)"
        # on PCs without one and every model load failed before using the CPU.
        import modules.core as core
        from modules import platform_info
        with patch.object(platform_info, "HAS_NVIDIA_DRIVER", False), \
             patch.object(platform_info, "HAS_CUDA_PROVIDER", True), \
             patch.object(core.onnxruntime, "get_available_providers", return_value=self.PROVIDERS):
            self.assertNotIn("CUDA (NVIDIA)", platform_info.accelerator_label())
            self.assertEqual(core.suggest_default_execution_provider(), "cpu")

    def test_with_the_driver_cuda_is_the_default(self):
        import modules.core as core
        from modules import platform_info
        with patch.object(platform_info, "HAS_NVIDIA_DRIVER", True), \
             patch.object(platform_info, "HAS_CUDA_PROVIDER", True), \
             patch.object(core.onnxruntime, "get_available_providers", return_value=self.PROVIDERS):
            self.assertEqual(platform_info.accelerator_label(), "CUDA (NVIDIA)")
            self.assertEqual(core.suggest_default_execution_provider(), "cuda")

    def test_windows_looks_for_the_driver_in_system32(self):
        from modules import platform_info
        with patch.object(platform_info, "IS_WINDOWS", True), \
             patch.dict(os.environ, {"SystemRoot": "C:\\Windows"}), \
             patch.object(platform_info.os.path, "isfile", side_effect=lambda p: p.endswith("nvcuda.dll")) as isfile:
            self.assertTrue(platform_info._detect_nvidia_driver())
        self.assertIn("System32", isfile.call_args[0][0])


class FfmpegPipesTest(unittest.TestCase):
    def test_no_ffmpeg_output_goes_to_a_pipe_nobody_reads(self):
        # A full stderr pipe stopped ffmpeg, and the render with it, for good.
        import subprocess
        from modules.processors.frame import core as frame_core
        started = []

        def popen(cmd, **kwargs):
            from unittest.mock import Mock
            started.append(kwargs)
            if len(started) == 2:
                raise OSError("not starting ffmpeg in a test")
            return Mock()

        with patch.object(frame_core.subprocess, "Popen", side_effect=popen):
            self.assertFalse(frame_core._run_pipe_pipeline(
                "in.mp4", "out.mp4", 30.0, None, [], 16, 16, 16 * 16 * 3, 1, "libx264", []))
        reader = started[0]
        self.assertEqual(reader["stdout"], subprocess.PIPE)  # the frames, read in the loop
        self.assertNotEqual(reader["stderr"], subprocess.PIPE)
        self.assertNotEqual(started[1]["stderr"], subprocess.PIPE)  # the writer


class LockedOutputTest(unittest.TestCase):
    def test_an_output_open_in_another_program_is_reported_and_the_result_kept(self):
        # Windows: WinError 32 escaped start(), the status stayed at
        # "Restoring audio..." and only the console said why.
        # The temp folder is cleaned when the window closes, so the result is
        # moved next to the locked file.
        import tempfile
        import modules.core as core
        import modules.globals
        from modules.utilities import get_temp_output_path
        said = []
        locked = PermissionError(13, "The process cannot access the file because it is being used by another process")
        with tempfile.TemporaryDirectory() as folder:
            target, output = os.path.join(folder, "in.mp4"), os.path.join(folder, "out.mp4")
            os.makedirs(os.path.dirname(get_temp_output_path(target)))
            open(get_temp_output_path(target), "wb").close()
            with patch.object(modules.globals, "keep_audio", False), \
                 patch.object(core, "move_temp", side_effect=locked), \
                 patch.object(core, "update_status", said.append):
                self.assertFalse(core._save_video(target, output))
            kept = os.path.join(folder, "out-new.mp4")
            self.assertTrue(os.path.isfile(kept))
        self.assertIn("is it open in another program", said[-1])
        self.assertIn(kept, said[-1])


class ProcessingOffTheUiThreadTest(unittest.TestCase):
    def test_start_returns_at_once_and_start_is_off_until_done(self):
        # Rendering ran in the click handler: Windows showed "Not Responding"
        # and offered to close the program, which killed the render.
        import threading
        import time
        import modules.ui as ui
        app = _app()
        release, ran_on = threading.Event(), []

        def start():
            ran_on.append(threading.current_thread())
            release.wait(5)

        main = ui.MainWindow(start, lambda *a, **k: None)
        with patch.object(ui, "is_image", return_value=False), patch.object(ui, "is_video", return_value=True), \
             patch.object(ui.QFileDialog, "getSaveFileName", return_value=("out.mp4", "")):
            began = time.monotonic()
            main._select_output_and_start()
            self.assertLess(time.monotonic() - began, 1.0)
            self.assertFalse(main.btn_start.isEnabled())
            self.assertFalse(main.btn_select_target.isEnabled())  # start() reads the target until done
            self.assertFalse(main.cb_swap_model.isEnabled())  # one video, one swap model
            release.set()
            deadline = time.monotonic() + 5
            while not main.btn_start.isEnabled() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
        self.assertTrue(main.btn_start.isEnabled())
        self.assertTrue(main.btn_select_target.isEnabled())
        self.assertTrue(main.cb_swap_model.isEnabled())
        self.assertIsNot(ran_on[0], threading.main_thread())
        main.deleteLater()

    def test_the_models_load_before_the_window_opens(self):
        # Loading holds Python's lock in native code for seconds, which froze
        # the window on the first click on Live, whichever thread loaded.
        import modules.core as core
        import modules.globals
        order = []
        with patch.object(core, "parse_args"), patch.object(core, "pre_check", return_value=True), \
             patch.object(core.ui, "load_switch_states", lambda: order.append("settings")), \
             patch("modules.processors.frame.core.load_frame_processor_module",
                   lambda name: order.append(name) or Mock(pre_check=lambda: True)), \
             patch.object(modules.globals, "frame_processors", ["face_swapper"]), \
             patch.object(modules.globals, "fp_ui", {"face_enhancer": True}), \
             patch.object(core, "limit_resources"), patch.object(modules.globals, "headless", False), \
             patch.object(modules.globals, "lang", "en", create=True), \
             patch.object(core, "preload_models", lambda: order.append("models")), \
             patch.object(core.ui, "init", lambda *a: order.append("window") or Mock(mainloop=lambda: None)):
            core.run()
        # The saved Swap model is what loads; a saved enhancer is not checked
        # (downloaded) at start, so an offline start doesn't exit over it.
        self.assertEqual(order, ["settings", "face_swapper", "models", "window"])


class NsfwFilterTest(unittest.TestCase):
    def test_without_a_keras_backend_nothing_is_processed_unfiltered(self):
        # requirements.txt has keras but no backend: the import failed inside
        # Start, the status froze, and Live showed the camera unfiltered.
        import builtins
        import modules.ui as ui
        real_import = builtins.__import__

        def no_backend(name, *args, **kwargs):
            if name == "modules.predicter":
                raise ModuleNotFoundError("No module named 'tf_keras'")
            return real_import(name, *args, **kwargs)

        said = []
        with patch.object(builtins, "__import__", no_backend), patch.object(ui, "update_status", said.append):
            self.assertTrue(ui.check_and_ignore_nsfw("target.mp4"))
        self.assertIn("pip install torch", said[-1])


class SwapModelMenuTest(unittest.TestCase):
    """The Swap model menu: the old inswapper_128 back on offer next to HyperSwap."""

    def test_the_menu_wins_over_dlc_swapper_and_auto_leaves_it_to_it(self):
        from modules.processors.frame import face_swapper
        import modules.globals
        with patch.object(face_swapper, "SWAPPER_NAME", "alphaface_256"):
            with patch.object(modules.globals, "swap_model", "inswapper_128"):
                self.assertEqual(face_swapper._wanted_model(), "inswapper_128")
            with patch.object(modules.globals, "swap_model", "auto"):
                self.assertEqual(face_swapper._wanted_model(), "alphaface_256")

    def test_picking_a_model_saves_it_and_loads_it_now(self):
        import modules.globals
        import modules.ui as ui
        from modules.processors.frame import face_swapper
        _app()
        calls, done = [], []
        with patch.object(modules.globals, "swap_model", "auto"), \
             patch.object(ui, "save_switch_states", lambda: calls.append(("saved", modules.globals.swap_model))), \
             patch.object(ui, "_in_background", lambda work, then=None: calls.append(("load", work)) or done.append(then)):
            main = ui.MainWindow(lambda: None, lambda *a, **k: None)
            main.cb_swap_model.setCurrentText("inswapper_128")
            self.assertEqual(modules.globals.swap_model, "inswapper_128")
            self.assertFalse(main.btn_start.isEnabled())  # a render now would change model partway
            done[0](None)
            self.assertTrue(main.btn_start.isEnabled())
            main.btn_start.setEnabled(False)  # for the check below
            main.deleteLater()
        self.assertEqual(calls, [("saved", "inswapper_128"), ("load", face_swapper.switch_face_swapper)])
        self.assertFalse(main.btn_start.isEnabled())  # until the switch is in place

    def test_an_unknown_saved_model_is_ignored(self):
        import json
        import tempfile
        import modules.globals
        import modules.ui as ui
        with tempfile.TemporaryDirectory() as folder, patch.object(modules.globals, "swap_model", "auto"):
            with open(os.path.join(folder, "switch_states.json"), "w") as f:
                json.dump({"swap_model": "no_such_model"}, f)
            here = os.getcwd()
            os.chdir(folder)
            try:
                ui.load_switch_states()
            finally:
                os.chdir(here)
            self.assertEqual(modules.globals.swap_model, "auto")

    def test_the_running_model_keeps_swapping_until_the_new_one_is_ready(self):
        # A switch first dropped the model: Live froze, or sent the camera
        # unswapped, for the whole load (a download included).
        import threading
        import modules.globals
        from modules.processors.frame import face_swapper
        loading, finish, locked_during_download = threading.Event(), threading.Event(), []
        new_model = face_swapper._Swapper256("hyperswap_1b_256", None)

        def load(said, wanted):
            loading.set()
            finish.wait(5)
            return new_model

        with patch.object(face_swapper, "FACE_SWAPPER", "old model"), \
             patch.object(face_swapper, "_LOADED_FOR", ""), \
             patch.object(modules.globals, "swap_model", "hyperswap_1b_256"), \
             patch.object(face_swapper, "_ensure_swapper_256",
                          lambda name: locked_during_download.append((name, face_swapper.THREAD_LOCK.locked())) or True), \
             patch.object(face_swapper, "_load_face_swapper", load), \
             patch.object(face_swapper, "update_status"):
            switch = threading.Thread(target=face_swapper.switch_face_swapper)
            switch.start()
            self.assertTrue(loading.wait(5))
            self.assertEqual(face_swapper.get_face_swapper(), "old model")  # at once, not after the load
            finish.set()
            switch.join(5)
            self.assertIs(face_swapper.get_face_swapper(), new_model)
            with patch.object(face_swapper, "_load_face_swapper", side_effect=AssertionError("loaded again")):
                face_swapper.switch_face_swapper()  # picked again: already loaded, nothing to do
            self.assertIs(face_swapper.get_face_swapper(), new_model)
        self.assertEqual(locked_during_download, [("hyperswap_1b_256", False)] * 2)  # downloads never hold the lock

    def test_a_pick_overtaken_by_a_newer_one_leaves_the_load_to_it(self):
        # Scrolling the menu starts one switch per model passed; each loaded
        # the newest pick, and the newest pick's own switch then skipped.
        import modules.globals
        from modules.processors.frame import face_swapper

        def download(name):
            modules.globals.swap_model = "inswapper_128"  # picked while this one downloads
            return True

        with patch.object(face_swapper, "FACE_SWAPPER", "old model"), \
             patch.object(face_swapper, "_LOADED_FOR", ""), \
             patch.object(modules.globals, "swap_model", "alphaface_256"), \
             patch.object(face_swapper, "_ensure_swapper_256", download), \
             patch.object(face_swapper, "_load_face_swapper", side_effect=AssertionError("loaded another pick")):
            face_swapper.switch_face_swapper()
            self.assertEqual(face_swapper._LOADED_FOR, "")

    def test_a_model_that_fell_back_to_inswapper_is_tried_again(self):
        # Offline at start, hyperswap fell back to inswapper_128 but was recorded
        # as loaded: picking it after the download skipped the load and repeated
        # "could not be downloaded". Auto (inswapper_128) then reloaded for nothing.
        import modules.globals
        from modules.processors.frame import face_swapper
        inswapper, hyper = object(), face_swapper._Swapper256("hyperswap_1a_256", None)
        loads = [inswapper, hyper]
        with patch.object(face_swapper, "FACE_SWAPPER", None), \
             patch.object(face_swapper, "_LOADED_FOR", None), \
             patch.object(face_swapper, "SWAPPER_NAME", ""), \
             patch.object(modules.globals, "swap_model", "hyperswap_1a_256"), \
             patch.object(face_swapper, "_ensure_swapper_256", return_value=True), \
             patch.object(face_swapper, "_load_face_swapper", lambda said, wanted: loads.pop(0)), \
             patch.object(face_swapper, "update_status"):
            self.assertIs(face_swapper.get_face_swapper(), inswapper)  # the fallback
            modules.globals.swap_model = "auto"
            face_swapper.switch_face_swapper()  # Auto is inswapper_128, which runs: no load
            self.assertEqual(loads, [hyper])
            modules.globals.swap_model = "hyperswap_1a_256"
            face_swapper.switch_face_swapper()  # picked again once it can load
            self.assertIs(face_swapper.get_face_swapper(), hyper)

    def test_two_switches_to_one_model_download_it_once(self):
        import tempfile
        import threading
        import time
        from modules import model_downloader
        from modules.processors.frame import face_swapper
        downloads = []

        def download(_name, _url, target, size):
            downloads.append(target)
            time.sleep(0.2)
            with open(target, "wb") as f:
                f.write(b"x" * size)
            return True

        with tempfile.TemporaryDirectory() as folder, \
             patch.object(face_swapper, "models_dir", folder), \
             patch.dict(face_swapper.SWAPPER_256, {"hyperswap_1a_256": ("release", 4, "sha")}), \
             patch.object(model_downloader, "_download", download):
            both = [threading.Thread(target=face_swapper._ensure_swapper_256, args=("hyperswap_1a_256",))
                    for _ in range(2)]
            for t in both:
                t.start()
            for t in both:
                t.join(5)
        self.assertEqual(len(downloads), 1)

    def test_a_failed_download_keeps_the_running_model(self):
        import modules.globals
        from modules.processors.frame import face_swapper
        said = []
        with patch.object(face_swapper, "FACE_SWAPPER", "old model"), \
             patch.object(modules.globals, "swap_model", "alphaface_256"), \
             patch.object(face_swapper, "_ensure_swapper_256", return_value=False), \
             patch.object(face_swapper, "_load_face_swapper", side_effect=AssertionError("loaded anyway")), \
             patch.object(face_swapper, "update_status", lambda text, *_: said.append(text)):
            face_swapper.switch_face_swapper()
            self.assertEqual(face_swapper.FACE_SWAPPER, "old model")
        self.assertIn("Could not download alphaface_256.onnx", said[-1])

    def test_async_live_drops_a_face_made_by_the_previous_model(self):
        # Its size differs (128 vs 256): pasted with the new alignment it
        # landed at half or double size in a corner of the face.
        import numpy as np
        from insightface.utils import face_align
        from types import SimpleNamespace
        from modules.processors.frame import face_swapper
        source = SimpleNamespace(normed_embedding=np.ones(512, np.float32))
        target = SimpleNamespace(kps=np.float32(face_align.arcface_dst + [60, 60]))
        frame = np.zeros((300, 300, 3), np.uint8)
        with patch.object(face_swapper, "FACE_SWAPPER", SimpleNamespace(input_size=(256, 256))):
            swapper = face_swapper.AsyncLiveSwapper()  # its thread asks for the (patched) model at start
            swapper._result = (source, np.zeros((128, 128, 3), np.uint8))  # made by inswapper_128
            with patch.object(face_swapper, "_put_latest"), \
                 patch.object(swapper, "FIRST_RESULT_WAIT_S", 0), \
                 patch.object(face_swapper, "paste_swapped_face", side_effect=AssertionError("pasted")):
                self.assertIs(swapper.swap(source, target, frame), frame)
            swapper.close()
            swapper._thread.join(5)


class ReviewFollowUpTest(unittest.TestCase):
    def test_a_failed_face_search_keeps_its_error(self):
        import time
        import modules.globals
        import modules.ui as ui
        app = _app()
        said = []
        main = ui.MainWindow(lambda: None, lambda *a, **k: None)
        with patch.object(modules.globals, "map_faces", True), \
             patch.object(ui, "is_image", return_value=True), \
             patch.object(ui, "get_unique_faces_from_target_image", side_effect=RuntimeError("disk full")), \
             patch.object(ui, "update_status", said.append):
            main._on_start()
            deadline = time.monotonic() + 5
            while not main.btn_start.isEnabled() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
        self.assertEqual(said[-1], "Processing failed: disk full")  # not "No faces found in target"
        main.deleteLater()

    def test_threads_queued_behind_a_failed_enhancer_load_do_not_retry_it(self):
        # Each of a render's worker threads waited on the lock, then made its
        # own attempt: a hanging network stalled the render once per thread.
        import threading
        import time
        from modules.processors.frame import face_enhancer_gpen256 as gpen
        attempts, raised = [], []

        def waiter():
            try:
                gpen.get_enhancer()
            except RuntimeError as error:
                raised.append(str(error))

        with patch.object(gpen, "ENHANCER", None), patch.object(gpen, "_FAILED_AT", None), \
             patch.object(gpen, "_obtain_model", lambda: attempts.append(1)), \
             patch("modules.model_downloader.download_note", return_value=None):
            gpen.THREAD_LOCK.acquire()
            queued = threading.Thread(target=waiter)
            queued.start()
            time.sleep(0.3)  # past the check before the lock, now waiting on it
            gpen._FAILED_AT, gpen._FAILED_WHY = time.monotonic(), "first attempt failed"
            gpen.THREAD_LOCK.release()
            queued.join(5)
        self.assertEqual(attempts, [])
        self.assertEqual(raised, ["first attempt failed"])

    def test_the_download_note_is_followed_by_ready(self):
        from unittest.mock import Mock
        from modules.processors.frame import face_enhancer_gpen256 as gpen
        said = []
        with patch.object(gpen, "ENHANCER", None), patch.object(gpen, "_FAILED_AT", None), \
             patch("modules.model_downloader.download_note", return_value="Downloading GPEN, please wait..."), \
             patch.object(gpen, "_obtain_model", return_value="GPEN.onnx"), \
             patch.object(gpen, "create_onnx_session", return_value=Mock()), \
             patch.object(gpen, "warmup_session"), \
             patch.object(gpen, "update_status", lambda text, *_: said.append(text)):
            gpen.get_enhancer()
        self.assertEqual(said, ["Downloading GPEN, please wait...", f"{gpen.MODEL_FILE} is ready."])

    def test_only_the_face_models_the_app_loads_are_required(self):
        # 1k3d68 (144 MB) and genderage are never loaded; failing to fetch them
        # stopped the app at start.
        from modules import model_downloader
        fetched = []
        with patch.object(model_downloader, "is_present", return_value=False), \
             patch.object(model_downloader, "ensure_model", lambda name, **_: fetched.append(name) or name):
            self.assertTrue(model_downloader.ensure_insightface_pack("buffalo_l"))
        self.assertEqual(sorted(os.path.basename(n) for n in fetched), ["2d106det.onnx", "det_10g.onnx", "w600k_r50.onnx"])

if __name__ == "__main__":
    unittest.main()
