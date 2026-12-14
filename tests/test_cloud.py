"""The cloud model: what is sent to Reactor, that a session is always ended
(it is paid by the second), where the key is kept, and what the window says.

Reactor's client is replaced by a stand-in: nothing here goes on line, and no
session is started or paid for.
"""
import asyncio
import copy
import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication  # noqa: E402

import licensed  # noqa
import trial_state  # noqa: E402
import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules import cloud, licence  # noqa: E402

_HOME = os.getcwd()
_FOLDER = None
_APP = None
_PHOTO = ""
XMAX, VIDU = "reactor/xmax-x2-1", "reactor/vidu-s2-editing"


def setUpModule():
    global _FOLDER, _APP, _PHOTO
    _FOLDER = tempfile.TemporaryDirectory()
    os.chdir(_FOLDER.name)  # the settings file written here is never the user's own
    _APP = QApplication.instance() or QApplication([])
    _PHOTO = os.path.join(os.getcwd(), "my holiday face.png")
    cv2.imwrite(_PHOTO, np.full((30, 40, 3), 128, np.uint8))


def tearDownModule():
    os.chdir(_HOME)
    _FOLDER.cleanup()


class _Track:
    def __init__(self, calls, name):
        self.calls, self.name, self.handler = calls, name, None

    def on_frame(self, handler):
        self.handler = handler

    def push_frame(self, frame):
        self.calls.append(("push", self.name, frame.shape, int(frame[0, 0, 0])))

    async def resume(self):
        self.calls.append(("resume", self.name))


class _Reactor:
    """Records what the app does with the client, in order."""
    made = []

    def __init__(self, model, api_key, fail_at=None, **options):
        self.calls = [("made", model, api_key, options)]
        self.handlers, self.status, self.out = {}, "disconnected", _Track(self.calls, "main_video")
        self.fail_at, self.closed, self.on_upload = fail_at, False, lambda: None
        _Reactor.made.append(self)

    def on(self, event, handler):
        self.handlers[event] = handler

    def track(self, name):
        return self.out

    def _step(self, what):
        self.calls.append(what)
        if self.fail_at == what[0]:
            raise RuntimeError(f"{what[0]} failed")

    async def connect(self):
        self._step(("connect",))
        if self.fail_at == "slow connect":
            await asyncio.sleep(30)  # Reactor has no free machine yet
        self.status = "ready"

    async def publish_track(self, name):
        self._step(("publish", name))
        return _Track(self.calls, name)

    async def upload_file(self, data, name=None, mime_type=None):
        self.uploaded = data
        self._step(("upload", name, mime_type))
        self.on_upload()
        return "file-ref"

    async def send_command(self, name, data):
        self._step(("command", name, data))

    async def disconnect(self):
        await asyncio.sleep(0.1)  # the real one takes a moment: cut short, the session would stay on
        self.calls.append(("disconnect",))
        self.status = "disconnected"

    def close(self):
        self.closed = True


def _sdk(fail_at=None, **more):
    def make(model, api_key, **options):
        return _Reactor(model, api_key, fail_at=fail_at, **options)
    return patch.dict(sys.modules, {"reactor_sdk": types.SimpleNamespace(Reactor=make, **more)})


def _frame(blue):
    frame = np.zeros((4, 6, 3), np.uint8)
    frame[:, :, 0] = blue  # BGR: the app's order
    return frame


def _state(phase, **more):
    return {"type": "session_state", "data": {"phase": phase, **more}}


class SessionTest(unittest.TestCase):
    def setUp(self):
        _Reactor.made.clear()

    def _run(self, model, frames=1, minutes=5, fail_at=None, during=lambda reactor: None):
        """One session over the stand-in; returns (the client, what was said, the frames shown)."""
        said, shown, stop, camera = [], [], threading.Event(), queue.Queue()
        for index in range(frames):
            camera.put((_frame(200 + index), 1.0 + index))

        async def session():
            task = asyncio.ensure_future(cloud.live(model, "rk_test", _PHOTO, camera, shown.append,
                                                    stop, said.append, minutes))
            while not _Reactor.made:  # the session makes its client in its first step
                await asyncio.sleep(0)
            reactor = _Reactor.made[-1]
            for _ in range(200):  # until the camera's frames are sent, or the session ended by itself
                if task.done() or camera.empty():
                    break
                await asyncio.sleep(0.005)
            if not task.done():
                during(reactor)
                await asyncio.sleep(0.05)
            stop.set()  # the preview window is closed
            await asyncio.wait_for(task, 5)
            return reactor

        with _sdk(fail_at):
            return asyncio.run(session()), said, shown

    def test_xmax_gets_the_photo_an_instruction_and_the_camera(self):
        reactor, said, shown = self._run(
            XMAX, frames=2,
            during=lambda r: r.out.handler(np.full((4, 6, 3), (10, 20, 30), np.uint8)))  # RGB from the model
        self.assertEqual(reactor.calls[0], ("made", XMAX, "rk_test",
                                            {"max_session_duration_seconds": 300}))  # Reactor's own limit
        self.assertEqual([c for c in reactor.calls if c[0] != "push"][1:], [
            ("connect",), ("publish", "source"), ("upload", "face.jpg", "image/jpeg"),
            ("command", "set_reference_image", {"reference_image": "file-ref"}),
            ("command", "set_prompt", {"prompt": cloud.PROMPT}),
            ("disconnect",)])
        # The camera's frames go up as RGB (the first is blue 200 in BGR, so its red is 0)...
        self.assertEqual([c for c in reactor.calls if c[0] == "push"],
                         [("push", "source", (4, 6, 3), 0), ("push", "source", (4, 6, 3), 0)])
        # ...and the model's come back to the app as BGR.
        self.assertEqual(shown[0][0, 0].tolist(), [30, 20, 10])
        # Closing the preview lets the disconnect finish (above) and the total is said.
        self.assertRegex(said[-1], r"^The cloud model is off\. That session: 0 min 00 s, about \$0\.00\.$")
        self.assertTrue(any("paid from now" in line for line in said))  # at ready, before any picture

    def test_vidu_starts_a_person_replacement_and_the_next_one_when_its_time_is_up(self):
        again = _state("ended", end_reason="max_duration")

        def during(reactor):
            # The same news comes more than once, also while the next edit is being started.
            reactor.on_upload = lambda: reactor.handlers["message"](again)
            reactor.handlers["message"](again)
            reactor.handlers["message"](_state("live"))

        reactor, _said, _shown = self._run(VIDU, during=during)
        edit = ("command", "start_edit", {"reference_image": "file-ref", "editing_type": "subject_replacement"})
        self.assertIn(("publish", "camera"), reactor.calls)
        self.assertEqual(reactor.calls.count(edit), 2)  # one more, not two: the model refuses a second
        self.assertIn(("resume", "main_video"), reactor.calls)  # as Vidu's example does at "live"
        self.assertEqual(reactor.calls[-1], ("disconnect",))

    def test_a_session_is_ended_whatever_goes_wrong(self):
        # It is paid by the second until it is ended: no failure may leave one running.
        for step in ("connect", "publish", "upload", "command"):
            _Reactor.made.clear()
            reactor, said, _shown = self._run(XMAX, fail_at=step)
            self.assertEqual(reactor.calls[-1], ("disconnect",), step)
            self.assertIn("could not run", said[-1], step)

    def test_whatever_ends_it_at_reactor_ends_the_session_and_is_said(self):
        # Left running it would stay paid with nothing to show.
        refusal = {"code": "UPSTREAM_REJECTED", "reason": "The reference image could not be used."}
        for what, happens, expected in (
            ("refused command", lambda r: r.handlers["message"]({"type": "command_error", "data": refusal}),
             "The cloud model stopped: The reference image could not be used. That session"),
            ("failed start", lambda r: r.handlers["message"](_state("failed", last_error=refusal)),
             "stopped: The reference image could not be used. That"),
            ("content rules", lambda r: r.handlers["message"](_state("ended", end_reason="content_policy")),
             "content rules"),
            ("another end", lambda r: r.handlers["message"](_state("ended", end_reason="upstream_interrupted")),
             "the edit ended (upstream_interrupted)"),
            ("error event", lambda r: r.handlers["error"](RuntimeError("the machine went away")),
             "the machine went away"),
            ("lost", lambda r: setattr(r, "status", "disconnected"), "connection to the cloud model was lost"),
        ):
            _Reactor.made.clear()
            reactor, said, _shown = self._run(VIDU, during=happens)
            self.assertIn(expected, said[-1], what)
            self.assertEqual(reactor.calls[-1], ("disconnect",), what)
            self.assertEqual(sum(c[0] == "command" for c in reactor.calls), 1, what)  # and not started again

    def test_closing_the_preview_does_not_wait_for_reactor_to_connect(self):
        # The window waits for this thread when it closes; held in connect() it
        # would hang until Reactor found a machine, and the session start with nobody there.
        started = time.monotonic()
        reactor, said, _shown = self._run(XMAX, frames=0, fail_at="slow connect")
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(reactor.calls[-1], ("disconnect",))
        self.assertTrue(reactor.closed)
        self.assertNotIn("That session", said[-1])  # it never became ready: nothing was billed

    def test_it_stops_by_itself_at_the_limit(self):
        reactor, said, _shown = self._run(XMAX, frames=0, minutes=0)  # a limit already reached
        self.assertEqual(reactor.calls[-1], ("disconnect",))
        self.assertIn("Stopped after 0 minutes", said[-1])

    def test_reactor_s_own_stop_at_the_limit_is_called_the_limit(self):
        # Its clock starts a little before the app's, so its stop comes first.
        reactor, said, _shown = self._run(XMAX, minutes=5 / 60,  # 5 seconds
                                          during=lambda r: setattr(r, "status", "disconnected"))
        self.assertIn("the limit set under More options", said[-1])

    def test_the_trial_used_up_ends_the_session_before_anything_is_paid(self):
        with trial_state.trial(0):
            reactor, said, _shown = self._run(XMAX, frames=2)
        self.assertNotIn(("connect",), reactor.calls)  # asked before connecting: Reactor is never paid
        self.assertFalse([c for c in reactor.calls if c[0] == "push"])  # and no camera picture went up
        self.assertEqual(said[-1], licence.OVER)  # no "That session": nothing was billed

    def test_the_trial_running_out_during_the_session_ends_it_as_its_limit_does(self):
        with trial_state.trial(0.5) as now:  # the first check passes; the clock then runs out under it
            reactor, said, _shown = self._run(XMAX, frames=2, during=lambda r: now.__setitem__(0, now[0] + 5))
        self.assertIn(("connect",), reactor.calls)
        self.assertEqual(reactor.calls[-1], ("disconnect",))  # the paid session is ended
        self.assertRegex(said[-1], "^" + licence.OVER + r" That session: ")

    def test_its_first_check_waits_off_the_session_s_loop(self):
        seen = []

        def spend(*args, **kwargs):
            try:
                asyncio.get_running_loop()
                seen.append("on the loop")
            except RuntimeError:
                seen.append("off the loop")
            return True

        with patch.object(licence, "spend", spend):
            self._run(XMAX, frames=1)
        self.assertEqual(seen[0], "off the loop")  # a wait there would have stalled the session

    def test_the_cost_is_said_while_it_runs_and_in_the_right_figures(self):
        with patch.object(cloud, "SAY_COST_EVERY_S", 0.0):
            _reactor, said, _shown = self._run(XMAX, frames=3)
        self.assertTrue(any("so far" in line for line in said), said)
        self.assertEqual(cloud._spent(XMAX, 90), "1 min 30 s, about $0.15")
        self.assertEqual(cloud._spent(VIDU, 600), "10 min 00 s, about $4.20")

    def test_the_photo_goes_upright_small_and_without_what_the_file_carries(self):
        # Vidu ignores a phone's rotation tag; the file's name and embedded data stay here.
        path = os.path.join(os.getcwd(), "phone.jpg")
        exif = Image.Exif()
        exif[0x0112] = 6  # held upright: stored lying on its side
        Image.new("RGB", (4000, 300), (90, 120, 150)).save(path, exif=exif)
        sent = Image.open(io.BytesIO(cloud._photo(path)))
        self.assertEqual((sent.format, sent.size), ("JPEG", (154, 2048)))  # upright, long side capped
        self.assertNotIn(0x0112, sent.getexif())
        reactor, _said, _shown = self._run(XMAX, frames=0)
        self.assertIsInstance(reactor.uploaded, bytes)  # the picture, not the file with its name
        with self.assertRaises(ValueError):
            cloud._photo(os.path.join(os.getcwd(), "missing.jpg"))


class KeyTest(unittest.TestCase):
    def setUp(self):
        self.store = {}
        keyring = types.SimpleNamespace(
            get_password=lambda service, name: self.store.get((service, name)),
            set_password=lambda service, name, value: self.store.__setitem__((service, name), value),
            delete_password=lambda service, name: self.store.pop((service, name)))
        for patcher in (patch.dict(sys.modules, {"keyring": keyring}),
                        patch.dict(os.environ, {}, clear=False),
                        patch.object(cloud, "_key_for_this_run", "")):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(cloud.KEY_ENV, None)

    def test_the_key_goes_to_the_keychain_and_not_to_the_settings_file(self):
        self.assertTrue(cloud.keep_key(" rk_secret "))
        self.assertEqual((cloud.key(), cloud.key_source()), ("rk_secret", "keychain"))
        self.assertEqual(list(self.store.values()), ["rk_secret"])
        with patch.object(modules.globals, "cloud_model", XMAX):
            ui.save_switch_states()
        with open(ui.SETTINGS_FILE) as handle:
            text = handle.read()
        self.assertNotIn("rk_secret", text)
        self.assertEqual(json.loads(text)["cloud_model"], XMAX)
        self.assertTrue(cloud.keep_key(""))  # forgotten
        self.assertEqual((cloud.key(), cloud.key_source(), self.store), ("", "", {}))

    def test_without_a_keychain_the_key_lasts_for_this_run(self):
        with patch.dict(sys.modules, {"keyring": None}):  # not installed
            self.assertFalse(cloud.keep_key("rk_now"))
            self.assertEqual((cloud.key(), cloud.key_source()), ("rk_now", "this run"))

    def test_a_key_in_the_environment_is_used_first(self):
        cloud.keep_key("rk_saved")
        with patch.dict(os.environ, {cloud.KEY_ENV: "rk_env"}):
            self.assertEqual((cloud.key(), cloud.key_source()), ("rk_env", "environment"))

    def test_checking_a_key_is_a_token_request_and_starts_nothing(self):
        asked = []

        def fetch_jwt(key, **options):
            asked.append((key, options))
            if key == "rk_bad":
                raise RuntimeError('could not exchange the API key for a token: 401 Unauthorized — {"error":"x"}')

        with _sdk(fetch_jwt=fetch_jwt):
            self.assertEqual(cloud.check_key("rk_good", XMAX), "")
            self.assertIn("did not accept the key", cloud.check_key("rk_bad", XMAX))
            # Two lines pasted at once: the error that would follow quotes the key on screen.
            answer = cloud.check_key("rk_SECRET\nrk_other", XMAX)
        self.assertEqual(asked[0], ("rk_good", {"models": [XMAX], "max_sessions": 1, "expires_after": 60}))
        self.assertEqual(len(asked), 2)
        self.assertNotIn("SECRET", answer)

    def test_reactor_s_refusals_are_told_apart_by_their_status(self):
        refusal = RuntimeError("session quota is zero")
        refusal.status = 403
        self.assertIn("Reactor refused this", cloud._plain(refusal))
        refusal.status = 402
        self.assertIn("payment reason", cloud._plain(refusal))
        # Digits and words that only look like one are left alone.
        self.assertEqual(cloud._plain(RuntimeError("no reply after 4010 ms from an accredited host")),
                         "no reply after 4010 ms from an accredited host")


class _Camera:
    """Stands in for the webcam."""
    actual_width, actual_height, actual_fps = 16, 16, 30.0

    def __init__(self, device_index=0):
        pass

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(0.01)
        return True, np.zeros((16, 16, 3), np.uint8)

    def release(self):
        pass


class WindowTest(unittest.TestCase):
    def setUp(self):
        keys = (*ui._DEFAULTS, "source_path", "source_paths", "opacity", "sharpness", "face_swapper_enabled",
                "mouth_mask_size", "mouth_mask", "camera_name", "show_more")
        before = {key: copy.deepcopy(getattr(modules.globals, key)) for key in keys if hasattr(modules.globals, key)}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in before.items()])
        modules.globals.cloud_model, modules.globals.cloud_minutes = "", 10
        modules.globals.map_faces = False
        modules.globals.swap_model = ui._DEFAULTS["swap_model"]  # a reset then loads no model
        self.key, self.source, self.said = "", "keychain", []
        for patcher in (patch.object(cloud, "_find_key", lambda: (self.key, self.source if self.key else "")),
                        patch.object(cloud, "installed", lambda: True),
                        patch.object(ui, "update_status", lambda text: self.said.append(text))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _window(self):
        with patch.object(ui, "load_switch_states"):
            main = ui.MainWindow(lambda: None, lambda *a, **k: None)
        self.addCleanup(main.deleteLater)
        main._camera_indices = [0]
        main.cb_camera.clear()
        main.cb_camera.addItem("Camera 0")
        main.cb_camera.setEnabled(True)  # the window switches the menu off on a machine without a camera
        return main

    def test_the_default_is_this_computer_and_nothing_is_paid(self):
        main = self._window()
        self.assertEqual(main.cb_cloud.currentIndex(), 0)
        self.assertNotIn("$", main.btn_live.text())
        self.assertTrue(main._cloud_details.isHidden())

    def test_the_model_card_comes_first_and_holds_the_settings_of_the_model_chosen(self):
        from PySide6.QtWidgets import QGroupBox
        main = self._window()
        column = main._more.layout()
        cards = [column.itemAt(i).widget() for i in range(column.count())
                 if isinstance(column.itemAt(i).widget(), QGroupBox)]
        model = cards[0]
        self.assertEqual(model.title(), "Model")
        self.assertTrue(model.isAncestorOf(main.cb_cloud) and model.isAncestorOf(main.cb_swap_model))
        self.assertNotIn("Cloud model (optional, paid)", [card.title() for card in cards])  # it is in "Model" now
        # Still used with a cloud model: the camera, its picture, the virtual camera; the rest also by a file swap.
        kept = (main.cb_camera, main.sw_virtual_camera, main.sw_mirror, main.cb_resolution, main.sw_occlusion,
                main.sw_many_faces, main.sw_poisson, main.cb_enhancer, main.cb_det_size, main.cb_swap_model,
                main.s_transparency, main.s_sharpness, main.s_mouth, main.sw_keep_fps)
        unused = (main.cb_smooth, main.sw_show_fps)  # read by the live swap on this computer only

        def check(cloud_chosen):
            self.assertEqual(main.cb_swap_model.isVisibleTo(model), not cloud_chosen)
            self.assertEqual(main.ed_cloud_key.isVisibleTo(model), cloud_chosen)
            self.assertEqual(main.cb_cloud_minutes.isVisibleTo(model), cloud_chosen)
            self.assertTrue(all(widget.isEnabled() for widget in kept))
            self.assertEqual([widget.isEnabled() for widget in unused], [not cloud_chosen] * len(unused))
            self.assertEqual(len(main._card_notes), 2)  # on "Face and picture" and on "Fine tuning"
            self.assertEqual([note.isHidden() for note in main._card_notes], [not cloud_chosen] * 2)

        check(False)
        main.cb_cloud.setCurrentIndex(1)
        check(True)
        self.assertIn("cloud model", main._card_notes[0].text())
        main.cb_cloud.setCurrentIndex(0)
        check(False)
        # Chosen while the webcam on this computer is on: it reads Smooth mode and Show speed until it is stopped.
        running = Mock(isVisible=lambda: True, cloud_model="")
        with patch.object(ui, "_WEBCAM_PREVIEW", running), patch.object(ui, "_MAIN", main):
            main.cb_cloud.setCurrentIndex(1)
            self.assertTrue(all(widget.isEnabled() for widget in unused))
            ui.WebcamPreviewWindow.closeEvent(running, Mock())  # Stop
            check(True)
        main.cb_cloud.setCurrentIndex(0)
        modules.globals.cloud_model = XMAX
        opened = self._window()  # as it opens with a cloud model saved
        self.assertFalse(opened.cb_smooth.isEnabled() or opened.sw_show_fps.isEnabled())
        self.assertTrue(opened._local_details.isHidden())
        self.assertFalse(any(note.isHidden() for note in opened._card_notes))

    def test_choosing_a_cloud_model_says_what_it_does_costs_and_cannot_do(self):
        _APP.setStyleSheet(ui.QSS)  # as the app runs: its paddings are part of the width
        self.addCleanup(_APP.setStyleSheet, "")
        modules.globals.show_more = True  # the widest the page gets, beside its scroll bar
        main = self._window()
        main.show()
        _APP.processEvents()
        page = main.centralWidget().widget()
        width = page.minimumSizeHint().width()
        main.cb_cloud.setCurrentIndex(1)
        _APP.processEvents()
        self.assertEqual(modules.globals.cloud_model, XMAX)
        self.assertIn("$0.10 a minute", main.btn_live.text())  # on the button that starts the paying
        # No sideways scroll bar: the page is no wider for it (a longer button label made it 100 px wider).
        self.assertLessEqual(page.minimumSizeHint().width(), width + 4)
        info = main._cloud_info.text()
        for part in ("whole person", "$6.12 an hour", "sent to Reactor", "delay", "consent",
                     "a machine ready for you", "Waiting for a machine is free"):
            self.assertIn(part, info)
        self.assertIn("$1.02 at most", main._cloud_limit_label.text())  # 10 minutes
        self.assertIn("No key yet", main._cloud_key_label.text())
        self.assertIn("Cloud model: XMAX X2.1", main._hardware_label.text())
        self.assertFalse(main._cloud_details.isHidden())
        main.cb_cloud_minutes.setCurrentIndex(cloud.MINUTES.index(30))
        self.assertEqual(modules.globals.cloud_minutes, 30)
        self.assertIn("$3.06 at most", main._cloud_limit_label.text())

    def test_back_to_recommended_settings_is_back_to_this_computer(self):
        modules.globals.cloud_model, modules.globals.cloud_minutes = VIDU, 60
        main = self._window()
        self.assertIn("$0.42", main.btn_live.text())
        main._on_reset()
        self.assertEqual((modules.globals.cloud_model, modules.globals.cloud_minutes), ("", 10))
        self.assertNotIn("$", main.btn_live.text())
        self.assertEqual(main.cb_cloud.currentIndex(), 0)

    def test_no_session_starts_without_a_photo_or_a_key(self):
        modules.globals.cloud_model = XMAX
        main = self._window()
        with patch.object(ui, "_open_webcam_preview", side_effect=AssertionError("started")) as opened:
            modules.globals.source_path = None
            main._on_live()
            self.assertIn("face photo", self.said[-1])
            modules.globals.source_path = _PHOTO
            main._on_live()
            self.assertIn("Reactor key", self.said[-1])
            with patch.object(cloud, "installed", lambda: False):
                self.key = "rk_test"
                main._on_live()
                self.assertIn("one more install", self.said[-1])
            opened.side_effect = None
            main._on_live()
            opened.assert_called_once_with(0)

    def test_a_second_click_shows_the_running_session_and_another_model_starts_afresh(self):
        modules.globals.cloud_model, modules.globals.source_path, self.key = XMAX, _PHOTO, "rk_test"
        modules.globals.map_faces = True  # its switch does not apply to a cloud model
        main = self._window()
        running = Mock(isVisible=lambda: True, camera_index=0, cloud_model=XMAX,
                       resolution=tuple(modules.globals.capture_resolution))
        with patch.object(ui, "_WEBCAM_PREVIEW", running), patch.object(ui, "_open_webcam_preview") as opened:
            main._on_live()
            opened.assert_not_called()       # a second session would be paid as well
            running.raise_.assert_called_once()
            running.cloud_model = VIDU
            main._on_live()
            opened.assert_called_once_with(0)

    def test_choosing_this_computer_ends_a_running_cloud_session(self):
        # It would go on sending the camera and costing money under "private, no charge per minute".
        modules.globals.cloud_model = XMAX
        main = self._window()
        running = Mock(isVisible=lambda: True, cloud_model=XMAX)
        with patch.object(ui, "_WEBCAM_PREVIEW", running):
            main.cb_cloud_minutes.setCurrentIndex(0)   # not a change of model: it stays on
            running.close.assert_not_called()
            main.cb_cloud.setCurrentIndex(0)
            running.close.assert_called_once()
            modules.globals.cloud_model = VIDU
            main._on_reset()                           # the same through "Back to recommended settings"
            self.assertEqual(running.close.call_count, 2)

    def test_a_checked_key_is_kept_and_the_box_is_emptied(self):
        modules.globals.cloud_model = XMAX
        main = self._window()
        kept = []
        with patch.object(ui, "_in_background", lambda work, then: then(work())), \
             patch.object(cloud, "check_key", lambda value, model: "" if value == "rk_typed" else "Reactor said no"), \
             patch.object(cloud, "keep_key", lambda value: kept.append(value) or True):
            main.ed_cloud_key.setText("rk_wrong")
            main._on_cloud_key()
            self.assertEqual(kept, [])  # a key Reactor refuses is not saved
            self.assertIn("Reactor said no", main._cloud_key_label.text())
            main.ed_cloud_key.setText("rk_typed")
            main._on_cloud_key()
            self.assertEqual(kept, ["rk_typed"])
            self.assertEqual(main.ed_cloud_key.text(), "")  # not left on screen
            self.assertIn("accepts the key", main._cloud_key_label.text())
            self.assertEqual(main.ed_cloud_key.echoMode(), ui.QLineEdit.EchoMode.Password)
            main._on_cloud_forget()
            self.assertEqual(kept, ["rk_typed", ""])

    def test_the_button_is_off_while_reactor_is_asked(self):
        modules.globals.cloud_model = XMAX
        main = self._window()
        main.ed_cloud_key.setText("rk_typed")
        with patch.object(ui, "_in_background") as asked:
            main._on_cloud_key()
            self.assertFalse(main.btn_cloud_key.isEnabled())  # a second click would ask again
            asked.assert_called_once()

    def test_the_line_about_the_key_says_where_it_really_is(self):
        modules.globals.cloud_model, self.key = XMAX, "rk_test"
        main = self._window()
        self.assertIn("saved in this computer's keychain", main._cloud_key_label.text())
        self.source = "this run"
        main._show_cloud()
        self.assertIn("until you close the app", main._cloud_key_label.text())
        self.source = "environment"  # a key saved here would never be used: say so, and take none
        main._show_cloud()
        self.assertIn(cloud.KEY_ENV, main._cloud_key_label.text())
        self.assertFalse(main.ed_cloud_key.isEnabled() or main.btn_cloud_forget.isEnabled())
        self.source = "keychain"     # a keychain that will not let go
        with patch.object(cloud, "keep_key", lambda value: False):
            main._on_cloud_forget()
        self.assertIn("could not be removed", main._cloud_key_label.text())

    def _worker(self, live, camera_frame=None):
        camera, processed, stop = queue.Queue(maxsize=1), queue.Queue(maxsize=2), threading.Event()
        self.processed = processed
        if camera_frame is not None:
            camera.put((camera_frame, 1.0))
        with patch.object(cloud, "live", live):
            worker = ui._CloudWorker(camera, processed, stop, 30.0)
            worker.start()
            self.assertTrue(worker.wait(5000))
        return processed, stop

    def test_the_camera_picture_is_never_shown_while_the_model_connects(self):
        # It would be the real face, in the preview and in the video call.
        modules.globals.cloud_model, modules.globals.virtual_camera = XMAX, False
        modules.globals.cloud_minutes, modules.globals.source_path, self.key = 30, _PHOTO, "rk_test"
        modules.globals.live_mirror = False
        shown, got = [], []

        async def live(model, key, photo, frames, show, stop_event, say, minutes):
            got.append((model, key, photo, minutes))
            shown.append(self.processed.get_nowait())  # what the preview has before the model answers
            show(np.full((544, 952, 3), 7, np.uint8))  # the model's first picture, in its own size

        processed, stop = self._worker(live, np.full((720, 1280, 3), 255, np.uint8))  # a bright camera frame
        self.assertLess(int(shown[0].mean()), 20)                    # a dark notice, not the camera
        self.assertEqual(processed.get_nowait().shape, (544, 952, 3))
        self.assertTrue(stop.is_set())                               # the session is over: the preview closes
        self.assertEqual(got, [(XMAX, "rk_test", _PHOTO, 30)])       # the limit chosen is the limit used

    def test_the_video_call_gets_the_model_s_picture_mirrored_and_not_stretched(self):
        modules.globals.cloud_model, modules.globals.virtual_camera = XMAX, True
        modules.globals.capture_resolution, modules.globals.live_mirror = (640, 480), True
        sent, closed = [], []
        pyvirtualcam = types.SimpleNamespace(
            PixelFormat=types.SimpleNamespace(BGR="bgr"),
            Camera=lambda **options: types.SimpleNamespace(send=sent.append, close=lambda: closed.append(options)))
        picture = np.full((544, 952, 3), 90, np.uint8)
        picture[:, :476] = 200  # the left half is the bright one

        async def live(model, key, photo, frames, show, stop_event, say, minutes):
            show(picture)
            modules.globals.virtual_camera = False  # switched off in the window while it runs
            show(picture)

        with patch.dict(sys.modules, {"pyvirtualcam": pyvirtualcam}):
            processed, _stop = self._worker(live)
        self.assertEqual(sent[-1].shape, (480, 640, 3))  # the size the video call was promised
        self.assertEqual(int(sent[-1][0].max()), 0)      # 952 x 544 fitted into 640 x 480: dark edges, not squeezed
        self.assertGreater(int(sent[-1][240, 600, 0]), int(sent[-1][240, 40, 0]))  # mirrored: bright on the right
        self.assertEqual(len(sent), 2)                   # the notice and one picture; none after the switch
        self.assertEqual(len(closed), 1)                 # and the virtual camera was closed with it

    def test_the_preview_uses_the_cloud_only_when_a_cloud_model_is_chosen(self):
        class Worker:
            def __init__(self, *args):
                pass

            def start(self):
                pass

            def wait(self, *args):
                return True

        class Cloud(Worker):
            pass

        with patch.object(ui, "VideoCapturer", _Camera), patch.object(ui, "_ProcessingWorker", Worker), \
             patch.object(ui, "_CloudWorker", Cloud):
            for model, expected in ((XMAX, Cloud), ("", Worker)):
                modules.globals.cloud_model = model
                window = ui.WebcamPreviewWindow(0)
                self.assertIs(type(window._processing_worker), expected)
                self.assertEqual(window.cloud_model, model)
                window.close()

    def test_what_was_chosen_is_there_at_the_next_start_and_nonsense_is_not_loaded(self):
        self.addCleanup(lambda: os.path.exists(ui.SETTINGS_FILE) and os.remove(ui.SETTINGS_FILE))
        modules.globals.cloud_model, modules.globals.cloud_minutes = VIDU, 30
        ui.save_switch_states()
        modules.globals.cloud_model, modules.globals.cloud_minutes = "", 10
        ui.load_switch_states()
        self.assertEqual((modules.globals.cloud_model, modules.globals.cloud_minutes), (VIDU, 30))
        with open(ui.SETTINGS_FILE, "w") as handle:
            json.dump({"settings": 2, "cloud_model": "someone/else", "cloud_minutes": 100000}, handle)
        modules.globals.cloud_model, modules.globals.cloud_minutes = "", 10
        ui.load_switch_states()
        self.assertEqual((modules.globals.cloud_model, modules.globals.cloud_minutes), ("", 10))


if __name__ == "__main__":
    unittest.main()
