"""The places that ask modules.licence: each test puts the licence in the trial, over
or offline (tests/trial_state.py) and fails if the line at its place is removed.

Runs offscreen, in a temporary working folder. No camera is opened, no model loaded, nothing goes on line: a
small video made here is cut half way by the trial through the real ffmpeg, with stand-ins for the processors.
"""
import contextlib
import copy
import io
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

import licensed  # noqa
import trial_state  # noqa: E402
import modules.globals  # noqa: E402
import modules.core as core  # noqa: E402
import modules.processors.frame.core as frame_core  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules import licence  # noqa: E402
from modules.processors.frame import face_enhancer, face_enhancer_gpen256, face_enhancer_gpen512  # noqa: E402
from modules.processors.frame import face_swapper  # noqa: E402

_HOME = os.getcwd()
_FOLDER = _APP = None
CUT = "The trial ended before this file was finished. Nothing was saved. "
STOPPED = "The job stopped. Nothing was saved. "


def setUpModule():
    global _FOLDER, _APP
    _FOLDER = tempfile.TemporaryDirectory()
    os.chdir(_FOLDER.name)  # the window's settings file is written here, never the user's own
    _APP = QApplication.instance() or QApplication([])


def tearDownModule():
    os.chdir(_HOME)
    _FOLDER.cleanup()


def _frame():
    return np.full((48, 64, 3), 90, np.uint8)


class _Clocked:
    """Stands in for a frame processor: each frame counts against the trial as the swap would
    (face_swapper.swap_face), then takes `step` seconds of the licence's clock."""
    NAME = "DLC.STAND-IN"

    def __init__(self, now, step=0.5):
        self.now, self.step, self.frames = now, step, 0

    def pre_start(self):
        return True

    def process_frame(self, source_face, frame, target_face=None):
        licence.spend(licence.SLACK_S)
        self.now[0] += self.step
        self.frames += 1
        return frame

    def process_frames(self, source_path, paths, progress=None):
        for path in paths:
            self.process_frame(None, None)
            if progress:
                progress.update(1)

    def process_video(self, source_path, paths):
        frame_core.process_video(source_path, paths, self.process_frames)

    def process_image(self, source_path, target_path, output_path, faces=3):
        for _face in range(faces):  # a photo with three faces, two seconds each
            self.now[0] += 2.0
            licence.spend(licence.SLACK_S)
        cv2.imwrite(output_path, np.full((48, 64, 3), 200, np.uint8))


class _Faces(_Clocked):
    """A frame with `faces` faces, each swap counted and then `step` seconds long: the last ones of a frame can run
    out of time and stay as they came, with no loop check after them."""

    def __init__(self, now, faces, step=2.0):
        super().__init__(now, step)
        self.faces, self.refused = faces, 0

    def process_frame(self, source_face, frame, target_face=None):
        for _face in range(self.faces):
            self.refused += not licence.spend(licence.SLACK_S)
            self.now[0] += self.step
        self.frames += 1
        return frame


class _LongPass(_Clocked):
    """One counted pass over a whole photo that takes `step` seconds (an enhancer over a large group photo)."""

    def process_image(self, source_path, target_path, output_path):
        licence.spend(licence.SLACK_S)
        self.now[0] += self.step
        cv2.imwrite(output_path, np.full((48, 64, 3), 200, np.uint8))


class FileJobTest(unittest.TestCase):
    """core.start and the frame loops: refused when locked, and a job cut half way leaves nothing behind."""

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="cut-job-")
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.said = []
        for name, value in (("source_path", None), ("target_path", None), ("output_path", os.path.join(self.folder, "out.mp4")),
                            ("frame_processors", ["face_swapper"]), ("keep_fps", False), ("keep_audio", False),
                            ("keep_frames", True),  # the working files of a cut job go all the same
                            ("many_faces", False), ("map_faces", False), ("nsfw_filter", False),
                            ("video_encoder", "libx264"), ("video_quality", 30), ("execution_threads", 4),
                            ("execution_providers", ["CPUExecutionProvider"]), ("headless", True)):
            self.enterContext(patch.object(modules.globals, name, value))
        self.enterContext(patch.object(core, "update_status", lambda text, scope="": self.said.append(text)))
        self.enterContext(patch.object(frame_core, "get_one_face", lambda frame: None))
        self.enterContext(patch.object(core, "release_resources", lambda: None))

    def processors(self, *stand_ins):
        for module in (core, frame_core):
            self.enterContext(patch.object(module, "get_frame_processors_modules", lambda names: list(stand_ins)))

    def video(self, frames=30):
        path = os.path.join(self.folder, "clip.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for index in range(frames):
            writer.write(np.full((48, 64, 3), index * 8, np.uint8))
        writer.release()
        modules.globals.target_path = path
        return path

    def assert_nothing_left(self, stand_in, frames=30):
        self.assertFalse(os.path.exists(modules.globals.output_path))
        self.assertEqual(sorted(os.listdir(self.folder)), ["clip.mp4"])  # no temp folder, no half-made video
        self.assertTrue(0 < stand_in.frames < frames, stand_in.frames)  # cut half way, not refused up front
        self.assertTrue(self.said[-1].startswith(CUT + licence.OVER), self.said[-1])
        alive = [p.name() for p in psutil.Process().children(recursive=True)]
        self.assertFalse([name for name in alive if "ffmpeg" in name], alive)  # ffmpeg is ended

    def test_a_video_cut_in_memory_leaves_no_file_and_exits_with_3(self):
        with trial_state.trial(3) as now:
            self.video()
            stand_in = _Clocked(now)
            self.processors(stand_in)
            with self.assertRaises(SystemExit) as raised:
                core.start()
        self.assertEqual(raised.exception.code, 3)
        self.assert_nothing_left(stand_in)
        self.assertFalse(any("Falling back" in line for line in self.said))  # a cut job is not done again on disk

    def test_a_video_cut_on_disk_leaves_no_frames_and_the_window_is_told(self):
        with trial_state.trial(3) as now, patch.object(modules.globals, "map_faces", True), patch.object(modules.globals, "headless", False):
            self.video()
            stand_in = _Clocked(now)
            self.processors(stand_in)
            self.assertIsNone(core.start())  # in the window: said, and nothing escapes into its thread
        self.assert_nothing_left(stand_in)

    def assert_saved_nothing(self):
        self.assertFalse(os.path.exists(modules.globals.output_path))
        self.assertEqual(sorted(os.listdir(self.folder)), ["clip.mp4"])
        self.assertTrue(self.said[-1].startswith(CUT + licence.OVER), self.said[-1])

    def test_a_video_whose_last_batch_ran_out_on_disk_is_not_saved(self):
        # One thread: the 12 frames are one batch, checked before it; the swaps inside it run out of time.
        with trial_state.trial(3) as now, patch.object(modules.globals, "map_faces", True), \
                patch.object(modules.globals, "execution_threads", 1):
            self.video(frames=12)
            stand_in = _Faces(now, faces=1, step=0.5)
            self.processors(stand_in)
            with self.assertRaises(SystemExit):
                core.start()
        self.assertGreater(stand_in.refused, 0)  # half swapped
        self.assert_saved_nothing()

    def test_a_video_whose_last_frame_ran_out_in_memory_is_not_saved(self):
        with trial_state.trial(1.2) as now:
            self.video(frames=1)
            stand_in = _Faces(now, faces=4)  # the fourth face of the last frame is past the slack
            self.processors(stand_in)
            with self.assertRaises(SystemExit):
                core.start()
        self.assertEqual((stand_in.frames, stand_in.refused), (1, 1))
        self.assert_saved_nothing()

    def test_a_job_the_server_stopped_says_so_not_that_the_trial_ended(self):
        with trial_state.trial(3, offline=licence.OFFLINE) as now:  # 3 s in hand, the next chunk failed
            self.video()
            stand_in = _Clocked(now)
            self.processors(stand_in)
            with self.assertRaises(SystemExit):
                core.start()
        self.assertEqual(self.said[-1], STOPPED + licence.OFFLINE)
        self.assertEqual(sorted(os.listdir(self.folder)), ["clip.mp4"])  # its temp folder went all the same

    def test_nothing_starts_while_locked_and_a_file_already_there_stays(self):
        with open(modules.globals.output_path, "wb") as file:
            file.write(b"an earlier result")
        stand_in = Mock(pre_start=Mock(side_effect=AssertionError("started")))
        self.processors(stand_in)
        for state, message in ((trial_state.trial(0), licence.OVER),
                               (trial_state.trial(0, offline=licence.OFFLINE), licence.OFFLINE)):
            self.video()
            with state:
                with self.assertRaises(SystemExit) as raised:
                    core.start()
                self.assertEqual(raised.exception.code, 3)
                self.assertEqual(self.said[-1], message)
                with patch.object(modules.globals, "headless", False):
                    self.assertIsNone(core.start())
        with open(modules.globals.output_path, "rb") as file:
            self.assertEqual(file.read(), b"an earlier result")

    def test_a_photo_the_trial_ran_out_on_is_not_saved(self):
        target = os.path.join(self.folder, "clip.png")
        cv2.imwrite(target, _frame())
        output = os.path.join(self.folder, "out.png")
        mine = os.path.join(self.folder, "temp", "clip")  # a folder of the user's own, named as a video's would be
        os.makedirs(mine)
        with open(os.path.join(mine, "my notes.txt"), "w") as file:
            file.write("mine")
        modules.globals.target_path, modules.globals.output_path = target, output
        with trial_state.trial(1) as now:
            self.processors(_Clocked(now))
            with self.assertRaises(SystemExit):
                core.start()
        self.assertFalse(os.path.exists(output))  # neither the copy of the target nor a half-swapped photo
        self.assertEqual(self.said[-1], CUT + licence.OVER)
        self.assertEqual(os.listdir(mine), ["my notes.txt"])  # a photo job made no temp folder: it removes none

    def long_photo(self, processor):
        """A photo job with `processor(now)` on a trial with 10 s in hand and time left on the server: saved, and
        no debt; what it cost."""
        target, output = os.path.join(self.folder, "clip.png"), os.path.join(self.folder, "out.png")
        cv2.imwrite(target, _frame())
        if os.path.exists(output):
            os.remove(output)
        modules.globals.target_path, modules.globals.output_path = target, output
        with trial_state.trial(10) as now:
            licence._s.left = 290
            self.processors(processor(now))
            core.start()
            self.assertTrue(os.path.exists(output))  # saved
            cost = 10 - licence._s.granted
            self.assertTrue(licence.spend(wait=False))  # no debt: the next Live click swaps at once
        return cost

    def test_a_long_photo_on_a_trial_with_time_left_is_saved_and_costs_gap_s_at_most(self):
        for step in (15, 40, 180):  # a slow computer, a large picture with an enhancer, a laptop asleep
            with self.subTest(step=step):
                self.assertLessEqual(self.long_photo(lambda now: _LongPass(now, step=step)), licence.GAP_S)

    def test_a_model_that_loads_after_the_enhancer_s_spend_loses_no_photo(self):
        def load(now):  # the enhancer's spend(), then its model loads lazily for 60 s (and here fails: no model)
            def slow():
                now[0] += 60
                raise RuntimeError("no model in the tests")
            for name, value in (("pre_start", lambda: True), ("get_face_enhancer", slow),
                                ("update_status", lambda *args: None), ("_REPORTED_LOAD_ERROR", None)):
                self.enterContext(patch.object(face_enhancer, name, value))
            return face_enhancer

        self.assertLessEqual(self.long_photo(load), licence.GAP_S)

    def test_a_photo_is_counted_before_the_target_is_copied(self):
        target, output = os.path.join(self.folder, "clip.png"), os.path.join(self.folder, "out.png")
        cv2.imwrite(target, _frame())
        with open(output, "wb") as file:
            file.write(b"an earlier result")
        stand_in = Mock(pre_start=lambda: True, process_image=Mock(side_effect=AssertionError("swapped")))
        self.processors(stand_in)
        modules.globals.target_path, modules.globals.output_path = target, output
        with patch.object(licence, "locked", lambda: False), patch.object(licence, "spend", lambda slack=0.0: False):
            with self.assertRaises(SystemExit):
                core.start()
        with open(output, "rb") as file:
            self.assertEqual(file.read(), b"an earlier result")

    def test_a_job_in_the_window_s_thread_never_leaves_it_busy(self):
        done, seen = [], []

        def cut():
            raise licence.Over()

        with patch.object(threading, "excepthook", lambda hook: seen.append(hook.exc_type)):
            ui._in_background(cut, done.append)
            until = time.monotonic() + 10
            while not done and time.monotonic() < until:
                _APP.processEvents()
                time.sleep(0.01)
        self.assertEqual(done, [None])
        self.assertEqual(seen, [licence.Over])  # and the thread did not end unseen


class SwapTest(unittest.TestCase):
    """The swap itself, and the enhancers alone: past the slack, the frame stays as it came."""
    OVER = -licence.SLACK_S  # the trial is over and the frame a loop began has had its slack

    def test_swap_face_leaves_the_frame_as_it_came(self):
        frame = _frame()
        with trial_state.trial(self.OVER), patch.object(face_swapper, "get_face_swapper") as model:
            self.assertIs(face_swapper.swap_face(Mock(), Mock(), frame), frame)
        model.assert_not_called()

    def test_smooth_mode_leaves_the_frame_as_it_came(self):
        frame = _frame()
        with trial_state.trial(self.OVER), patch.object(face_swapper, "FACE_SWAPPER", Mock(input_size=(128, 128))):
            swapper = face_swapper.AsyncLiveSwapper()
            self.addCleanup(swapper.close)
            self.assertIs(swapper.swap(Mock(normed_embedding=np.ones(512)), Mock(kps=np.zeros((5, 2))), frame), frame)
        self.assertEqual(swapper._queued, 0)  # nothing went to the model

    def test_the_enhancers_alone_are_no_free_feature(self):
        frame = _frame()
        for module in (face_enhancer, face_enhancer_gpen256, face_enhancer_gpen512):
            with trial_state.trial(self.OVER), patch.object(module, "enhance_face") as enhance, \
                    patch.object(module, "get_one_face", Mock(return_value=Mock()), create=True):
                self.assertIs(module.process_frame(None, frame), frame, module.NAME)
            enhance.assert_not_called()


class _Window(unittest.TestCase):
    def setUp(self):
        keys = (*ui._DEFAULTS, "source_path", "source_paths", "target_path", "engine")
        before = {key: copy.deepcopy(getattr(modules.globals, key)) for key in keys if hasattr(modules.globals, key)}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in before.items()])
        modules.globals.map_faces = modules.globals.engine = False
        modules.globals.cloud_model = ""
        self.said = []
        self.enterContext(patch.object(ui, "update_status", self.said.append))

    def window(self):
        self.destroyed = Mock()
        with patch.object(ui, "load_switch_states"), \
                patch.object(ui, "get_available_cameras", return_value=([0], ["Camera 0"])):
            main = ui.MainWindow(lambda: None, self.destroyed)
        self.addCleanup(main.deleteLater)
        main._licence_timer.stop()  # the test ticks it
        return main


class LiveTest(_Window):
    """The live session and the starts of the window."""

    def worker(self, *processors):
        capture, shown, stop = queue.Queue(), queue.Queue(), threading.Event()
        capture.put((_frame(), time.perf_counter()))
        worker = ui._ProcessingWorker(capture, shown, stop, 30.0)
        with patch.object(ui, "get_frame_processors_modules", lambda names: list(processors)), \
                patch.object(ui, "detect_one_face_fast", lambda frame: None), \
                patch.object(modules.globals, "virtual_camera", False):
            done = threading.Thread(target=worker.run, daemon=True)  # the loop itself, without a QThread
            done.start()
            done.join(10)
        alive = done.is_alive()
        stop.set()  # whatever happened, the loop ends with the test
        self.assertFalse(alive)  # it left the loop by itself
        return shown, stop

    def test_the_session_ends_and_the_camera_picture_is_never_shown(self):
        with trial_state.trial(0):
            shown, stop = self.worker()
        self.assertTrue(stop.is_set())  # the window closes, as when the camera goes silent
        self.assertTrue(shown.empty())
        self.assertEqual(self.said, [licence.OVER])  # said once

    def test_a_frame_whose_swap_ran_out_of_time_is_not_shown(self):
        with trial_state.trial(1) as now:
            # Two seconds a face: the third swap is past the slack and leaves the real face.
            shown, stop = self.worker(_Clocked(now, step=2), _Clocked(now, step=2), _Clocked(now, step=2))
        self.assertTrue(stop.is_set())
        self.assertTrue(shown.empty())

    def test_the_preview_draws_no_swap(self):
        preview = ui.PreviewWindow()
        self.addCleanup(preview.deleteLater)
        modules.globals.source_path, modules.globals.target_path = "face.png", "clip.mp4"
        with trial_state.trial(0), patch.object(ui, "get_video_frame", side_effect=AssertionError("drawn")):
            preview.refresh_frame(0)
        self.assertEqual(self.said, [licence.OVER])

    def test_the_preview_does_not_wait_on_the_window_s_thread_and_draws_once_the_seconds_come(self):
        class Drawn(Exception):
            pass

        preview = ui.PreviewWindow()
        self.addCleanup(preview.deleteLater)
        modules.globals.source_path, modules.globals.target_path = "face.png", "clip.mp4"
        with trial_state.trial(0):
            s = licence._s
            s.got, s.left, s.fetching = False, 290, True  # the run's first chunk is on its way
            with patch.object(ui, "get_video_frame", side_effect=AssertionError("drawn")):
                began = time.monotonic()
                preview.refresh_frame(0)
                self.assertLess(time.monotonic() - began, 0.5)  # the window did not wait
            self.assertEqual(self.said, [licence.CHECKING])
            self.assertTrue(preview._licence_poll)  # drawn again in a moment
            s.fetching, s.got, s.granted = False, True, 10.0  # granted
            preview.show()
            self.addCleanup(preview.hide)
            with patch.object(ui, "get_video_frame", side_effect=Drawn):
                with self.assertRaises(Drawn):
                    preview._licence_again()

    def test_nothing_is_started_while_locked(self):
        main = self.window()
        cv2.imwrite("face.png", _frame())
        modules.globals.source_path = os.path.abspath("face.png")
        mapper = ui.LiveMapperDialog(0, [])
        self.addCleanup(mapper.deleteLater)
        with patch.object(ui, "_open_webcam_preview") as opened, patch.object(ui, "_in_background") as job, \
                patch.object(main, "_select_output_and_start") as asked, patch.object(ui, "has_valid_map", lambda: True), \
                patch.object(ui, "simplify_maps"), patch("modules.face_analyser.get_face_analyser"), \
                patch.object(face_swapper, "get_face_swapper"), patch.object(face_swapper, "get_occluders"), \
                patch.object(face_swapper, "keep_live_choices"), patch.object(ui, "save_switch_states"):
            for state, message in ((trial_state.trial(0), licence.OVER), (trial_state.trial(0, licence.NO_SERVER),
                                                                         licence.NO_SERVER)):
                with state:
                    self.said.clear()
                    main._on_live()
                    mapper._on_submit()
                    main._on_start()
                    main.save_to(os.path.abspath("out.png"))
                    self.assertEqual(self.said, [message] * 4)
            opened.assert_not_called()
            job.assert_not_called()
            asked.assert_not_called()
            main._on_live()  # licensed again: it starts
            opened.assert_called_once_with(0)


class DialogTest(_Window):
    """The Qt window's code dialog (section 8)."""

    def test_while_over_it_is_up_and_cannot_be_closed(self):
        main = self.window()
        main.show()
        self.addCleanup(main.hide)
        with trial_state.trial(0), patch.object(licence, "enter") as enter, patch.object(licence, "retry") as retry, \
                patch.object(ui.webbrowser, "open") as opened:
            main._licence_tick()
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
            self.assertTrue(dialog.isVisible())
            self.assertEqual(dialog.windowModality(), Qt.WindowModality.ApplicationModal)
            self.assertFalse(dialog.windowFlags() & Qt.WindowType.WindowCloseButtonHint)
            self.assertEqual(dialog._message.text(), licence.OVER)
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            dialog.close()  # the window's X
            dialog.reject()
            self.assertTrue(dialog.isVisible())
            self.assertIs(dialog.focusWidget(), dialog.field)
            self.assertEqual(dialog.field.echoMode(), dialog.field.EchoMode.Normal)
            self.assertTrue([label for label in dialog.findChildren(QLabel) if label.buddy() is dialog.field])
            QTest.keyClicks(dialog.field, "abcde-fghij")
            QTest.keyClick(dialog.field, Qt.Key.Key_Return)  # Enter is Unlock
            enter.assert_called_once_with("abcde-fghij")
            self.assertTrue(dialog.btn_retry.isHidden())  # only when the server could not be reached
            dialog.btn_buy.click()
            dialog.btn_help.click()
            self.assertEqual([c.args[0] for c in opened.call_args_list], [licence.BUY, licence.HELP])
            licence._s.busy = True  # a code is being checked
            main._licence_tick()
            self.assertEqual((dialog.btn_unlock.isEnabled(), dialog.btn_unlock.text()), (False, "Checking…"))
            licence._s.busy, licence._s.note = False, licence.REFUSED["unknown_code"]
            main._licence_tick()
            self.assertEqual(dialog._note.text(), licence.REFUSED["unknown_code"])
            self.assertEqual(dialog.field.text(), "abcde-fghij")  # what was typed stays
            licence._s.failed = licence.OFFLINE
            main._licence_tick()
            self.assertEqual(dialog._message.text(), licence.OFFLINE)
            self.assertFalse(dialog.btn_retry.isHidden())
            dialog.btn_retry.click()
            retry.assert_called_once_with()
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.assertTrue(dialog.isVisible())
            licence._s.licensed = True  # the code was good
            main._licence_tick()
            self.assertFalse(dialog.isVisible())  # closes by itself
            self.assertEqual(dialog.field.text(), "")

    def test_try_again_is_offered_only_where_it_can_help_and_shows_that_it_works(self):
        main = self.window()
        with trial_state.trial(0, offline=licence.NO_SERVER):
            main._licence_tick()
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
            self.assertTrue(dialog.btn_retry.isHidden())
            licence._s.failed = licence.NO_DEVICE
            main._licence_tick()
            self.assertTrue(dialog.btn_retry.isHidden())
            licence._s.failed = licence.OFFLINE
            main._licence_tick()
            self.assertFalse(dialog.btn_retry.isHidden())
            self.assertEqual((dialog.btn_retry.isEnabled(), dialog.btn_retry.text()), (True, "Try again"))
            licence._s.fetching = True  # the request is on its way
            main._licence_tick()
            self.assertEqual((dialog.btn_retry.isEnabled(), dialog.btn_retry.text()), (False, "Checking…"))
            licence._s.fetching = False
            dialog.hide()

    def test_unlock_with_nothing_typed_asks_for_the_code_and_sends_nothing(self):
        main = self.window()
        with trial_state.trial(0), patch.object(licence, "enter") as enter:
            main._licence_tick()
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
            dialog.field.setText(" \t")  # spaces alone
            dialog.btn_unlock.click()
            enter.assert_not_called()
            self.assertEqual(dialog._note.text(), "Type or paste the code first.")
            main._licence_tick()
            self.assertEqual(dialog._note.text(), "Type or paste the code first.")  # the tick keeps it
            QTest.keyClicks(dialog.field, "abc")
            dialog.btn_unlock.click()
            enter.assert_called_once_with(" \tabc")  # as typed: licence.activate drops the whitespace
            main._licence_tick()
            self.assertEqual(dialog._note.text(), "")
            dialog.hide()

    def test_up_by_itself_it_goes_by_itself_and_forgets_an_earlier_opening(self):
        main = self.window()
        with trial_state.trial(0, offline=licence.OFFLINE), patch.object(licence, "enter"):
            main._licence_tick()
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
            self.assertTrue(dialog.isVisible())
            QTest.keyClicks(dialog.field, "wrong-code")
            dialog.btn_unlock.click()
            licence._s.note = licence.REFUSED["unknown_code"]
            main._licence_tick()
            self.assertEqual(dialog._note.text(), licence.REFUSED["unknown_code"])
            licence._s.failed, licence._s.granted, licence._s.left = "", 0.0, 290  # "Try again" worked
            main._licence_tick()
            self.assertFalse(dialog.isVisible())  # as the page: the trial is back, the dialog goes
            licence._s.left = 0  # later the trial is over
            main._licence_tick()
            self.assertTrue(dialog.isVisible())
            self.assertEqual((dialog.field.text(), dialog._note.text()), ("", ""))  # nothing from before
            QTest.keyClicks(dialog.field, "wrong-code")
            dialog.btn_unlock.click()
            main._licence_tick()  # the same answer to a new try is shown
            self.assertEqual(dialog._note.text(), licence.REFUSED["unknown_code"])
            dialog.hide()

    def test_opened_by_enter_a_code_it_stays(self):
        main = self.window()
        with trial_state.trial(272):
            main.btn_code.click()
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
            for _tick in range(3):
                main._licence_tick()
            self.assertTrue(dialog.isVisible())
            dialog.hide()

    def test_the_system_s_quit_goes_through_while_it_is_locked(self):
        # In a child: Qt's Quit event closes every window of the process and stops its event loops for good.
        script = r"""
import os, sys, tempfile
from unittest.mock import Mock, patch
sys.path[:0] = [sys.argv[1] + "/tests", sys.argv[1]]
os.chdir(tempfile.mkdtemp(prefix="quit-"))
import trial_state
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
import modules.globals, modules.ui as ui
modules.globals.engine = False
ui.update_status = lambda *a: None
destroyed = Mock()
with patch.object(ui, "load_switch_states"), patch.object(ui, "save_switch_states"),         patch.object(ui, "get_available_cameras", return_value=([0], ["Camera 0"])):
    main = ui.MainWindow(lambda: None, destroyed)
    main._licence_timer.stop()
    with trial_state.trial(0):
        main.show()
        main._licence_tick()
        dialog = main._licence_dialog
        dialog.reject()
        up = dialog.isVisible()   # Escape and the X are still refused
        QCoreApplication.postEvent(app, QEvent(QEvent.Type.Quit))
        for _ in range(5):
            app.processEvents()
        print("RESULT", up, dialog.isVisible(), main.isVisible(), destroyed.called)
"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run([sys.executable, "-c", script, root], stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, timeout=120, cwd=tempfile.gettempdir(),
                             env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}).stdout
        self.assertIn("RESULT True False False True", out, out)

    def test_quit_ends_the_program_as_the_window_s_own_quit(self):
        main = self.window()
        with trial_state.trial(0), patch.object(ui, "save_switch_states") as saved:
            main._licence_tick()
            self.addCleanup(main._licence_dialog.deleteLater)
            main._licence_dialog.btn_quit.click()
        saved.assert_called_once()
        self.destroyed.assert_called_once()

    def test_during_the_trial_the_title_says_what_is_left_and_the_dialog_can_be_closed(self):
        main = self.window()
        with trial_state.trial(272):
            main._licence_tick()
            self.assertTrue(main.windowTitle().endswith(" - Trial: 4:32 left."), main.windowTitle())
            self.assertIsNone(main._licence_dialog)  # not by itself during the trial
            self.assertFalse(main.btn_code.isHidden())
            main.btn_code.click()  # "Enter a code"
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
            self.assertTrue(dialog.isVisible())
            self.assertTrue(dialog.windowFlags() & Qt.WindowType.WindowCloseButtonHint)
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.assertFalse(dialog.isVisible())
        main._licence_tick()  # licensed (tests/licensed.py)
        self.assertEqual(main.windowTitle(), main._title)
        self.assertTrue(main.btn_code.isHidden())

    def test_its_words_go_through_the_window_s_translation(self):
        main = self.window()
        with trial_state.trial(0), patch.object(ui, "_LANG", Mock(_=lambda text: "T:" + text)):
            main._licence_tick()
            dialog = main._licence_dialog
            self.addCleanup(dialog.deleteLater)
        self.assertEqual([dialog.windowTitle(), dialog.btn_unlock.text(), dialog.btn_buy.text(), dialog.btn_quit.text()],
                         ["T:Enter a code", "T:Unlock", "T:Get a code", "T:Quit"])
        self.assertEqual(dialog._message.text(), "T:" + licence.OVER)

    def test_never_in_the_engine(self):
        modules.globals.engine = True  # the window is offscreen there: a modal dialog would hang the app
        with patch.object(ui, "load_switch_states"), \
                patch.object(ui, "get_available_cameras", return_value=([0], ["Camera 0"])):
            main = ui.MainWindow(lambda: None, lambda *a: None)
        self.addCleanup(main.deleteLater)
        self.assertFalse(hasattr(main, "_licence_timer"))
        with trial_state.trial(0):
            main.open_licence()
        self.assertIsNone(main._licence_dialog)
        self.assertTrue(main.btn_code.isHidden())


class CommandLineTest(unittest.TestCase):
    """core.run: --code, the wait at start, exit status 3 with one printed line."""

    def run_core(self, code=None, headless=True):
        printed = io.StringIO()

        def parse_args():
            core._code = code
            modules.globals.headless = headless

        with patch.object(core, "parse_args", parse_args), patch.object(modules.globals, "headless", headless), \
                patch.object(modules.globals, "engine", False), patch.object(core, "_code", None), \
                patch.object(core.ui, "load_switch_states"), contextlib.redirect_stdout(printed), \
                patch.object(core, "pre_check", return_value=False) as checked:  # exits with 1 once it got that far
            with self.assertRaises(SystemExit) as raised:
                core.run()
        return raised.exception.code, printed.getvalue(), checked.called

    def test_the_option_is_there(self):
        before, enhancers = dict(vars(modules.globals)), dict(modules.globals.fp_ui)
        self.addCleanup(lambda: (vars(modules.globals).update(before), modules.globals.fp_ui.update(enhancers)))
        with patch.object(sys, "argv", ["run.py", "--code", "ABCDE-FGHIJ"]), patch("signal.signal"), \
                patch.object(core, "_code", None):
            core.parse_args()
            self.assertEqual(core._code, "ABCDE-FGHIJ")

    def test_a_refused_code_on_a_locked_computer_exits_with_3_and_says_why(self):
        with trial_state.trial(0), \
                patch.object(licence, "activate", return_value=(False, licence.REFUSED["unknown_code"])) as asked:
            status, printed, went_on = self.run_core("WRONG")
        asked.assert_called_once_with("WRONG")
        self.assertEqual((status, printed, went_on), (3, licence.REFUSED["unknown_code"] + "\n", False))

    def test_a_failed_code_on_an_unlocked_computer_carries_on(self):
        for said in (licence.UNREACHED, licence.REFUSED["code_off"], licence.REFUSED["too_many_tries"]):
            with patch.object(licence, "activate", return_value=(False, said)) as asked:  # licensed (licensed.py)
                self.assertEqual(self.run_core("GOOD-BUT-OFF"), (1, said + "\n", True))
            asked.assert_called_once_with("GOOD-BUT-OFF")  # a code typed on purpose is still sent
        with trial_state.trial(120), patch.object(licence, "activate", return_value=(False, licence.UNREACHED)):
            self.assertEqual(self.run_core("X"), (1, licence.UNREACHED + "\n", True))  # trial time left

    def test_a_good_code_unlocks_and_goes_on_with_what_was_asked(self):
        with patch.object(licence, "activate", return_value=(True, licence.UNLOCKED)):
            self.assertEqual(self.run_core("GOOD"), (1, licence.UNLOCKED + "\n", True))

    def test_locked_on_the_command_line_one_line_and_3_before_any_model(self):
        with trial_state.trial(0), patch.object(licence, "start") as started:
            self.assertEqual(self.run_core(), (3, licence.OVER + "\n", False))
        started.assert_called_once_with(wait=8)

    def test_still_asking_after_the_wait_says_the_server_was_not_reached(self):
        with trial_state.trial(0), patch.object(licence, "start"):
            licence._s.answered, licence._s.fetching = False, True   # the request is still on its way
            self.assertEqual(licence.status()["state"], "checking")
            self.assertEqual(self.run_core(), (3, licence.OFFLINE + "\n", False))

    def test_the_window_waits_for_nobody_and_shows_the_lock_itself(self):
        with trial_state.trial(0), patch.object(licence, "start") as started:
            status, printed, went_on = self.run_core(headless=False)
        started.assert_called_once_with(wait=0)
        self.assertEqual((status, printed, went_on), (1, "", True))


if __name__ == "__main__":
    unittest.main()
