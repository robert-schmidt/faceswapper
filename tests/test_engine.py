"""The desktop app's engine (modules.engine): the window without a screen, asked over 127.0.0.1.

Runs under Qt's offscreen platform, in a temporary working folder so the
settings file read and written is never the user's own. No camera is opened
and no model is loaded: stand-ins take their place.
"""
import copy
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import Mock, patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication  # noqa: E402

import licensed  # noqa
import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules import cloud, engine, face_analyser, licence  # noqa: E402
from modules.processors.frame import face_swapper  # noqa: E402

_HOME = os.getcwd()
_KEPT = ("_APP", "_MAIN", "_PREVIEW", "_LANG", "_BRIDGE", "FRAME_SINK")
_SETTINGS = (*ui._DEFAULTS, "source_path", "source_paths", "target_path", "opacity", "sharpness",
             "mouth_mask", "mouth_mask_size")
_FOLDER = _APP = _DOOR = _BEFORE = _NO_KEY = None


def setUpModule():
    global _FOLDER, _APP, _DOOR, _BEFORE, _NO_KEY
    _NO_KEY = patch.object(cloud, "_find_key", return_value=("", ""))  # this computer's keychain is never asked
    _NO_KEY.start()
    _FOLDER = tempfile.TemporaryDirectory()
    os.chdir(_FOLDER.name)
    _APP = QApplication.instance() or QApplication([])
    _BEFORE = ({name: getattr(ui, name) for name in _KEPT},
               {key: copy.deepcopy(getattr(modules.globals, key)) for key in _SETTINGS})
    for key, value in ui._DEFAULTS.items():  # whatever another test file left behind
        setattr(modules.globals, key, copy.deepcopy(value))
    modules.globals.source_path, modules.globals.source_paths, modules.globals.target_path = None, [], None
    # The watcher of the app's presence would read the test runner's own input.
    with patch.object(engine, "_until_the_app_is_gone", lambda *_pipe: None):
        _DOOR = engine.open_door()
    # One camera, whatever the test machine has: the window asks once and keeps the answer, also when a reset rebuilds it.
    with patch.object(ui, "load_switch_states"), patch.object(ui, "get_available_cameras", return_value=([0], ["Camera 0"])):
        modules.globals.map_faces = True  # as saved by the window: its face chooser cannot be shown by the app
        ui.init(lambda: None, lambda *a, **k: None, "en")
    engine.attach()


def tearDownModule():
    engine._CALLER.deleteLater()  # with its timer
    engine._CALLER = None
    ui._MAIN.deleteLater()
    for name, value in _BEFORE[0].items():
        setattr(ui, name, value)
    for key, value in _BEFORE[1].items():
        setattr(modules.globals, key, value)
    _APP.setStyleSheet("")
    _APP.processEvents()
    os.chdir(_HOME)
    _FOLDER.cleanup()
    _NO_KEY.stop()


def _while_qt_runs(work):
    """work() on another thread, as the app's requests arrive, while this one is the window's."""
    out = {}
    thread = threading.Thread(target=lambda: out.update(value=work()))
    thread.start()
    while thread.is_alive():
        _APP.processEvents()
        time.sleep(0.002)
    return out.get("value")


def _ask(what, body=None, door=None):
    """One request -> (HTTP status, the answer as JSON or bytes)."""
    def go():
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{door or _DOOR}/{what}", data=data), timeout=20) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()

    code, said = _while_qt_runs(go)
    try:
        return code, json.loads(said)
    except ValueError:
        return code, said


def _call(do, **said):
    return _ask("call", {"do": do, **said})


def _option(state, name):
    return next(option for option in state["options"] if option["name"] == name)


class _Camera:
    """Stands in for the webcam."""
    actual_width, actual_height, actual_fps = 64, 48, 30.0

    def __init__(self, device_index=0):
        pass

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(0.01)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


class _Swap:
    """Stands in for the swap's thread: the preview's own queue is fed by the test."""

    def __init__(self, *args):
        pass

    def start(self):
        pass

    def wait(self, *args):
        return True


class EngineTest(unittest.TestCase):
    def setUp(self):
        before = {key: copy.deepcopy(getattr(modules.globals, key)) for key in _SETTINGS}

        def back():
            _call("stop")
            _call("reset")
            for key, value in before.items():
                setattr(modules.globals, key, value)

        self.addCleanup(back)

    def _live(self):
        """Start webcam, with stand-ins for the camera, the models and the swap."""
        photo = os.path.join(os.getcwd(), "face.png")
        cv2.imwrite(photo, np.full((600, 300, 3), 200, np.uint8))
        self.assertEqual(_call("photos", paths=[photo])[0], 200)
        with patch.object(ui, "VideoCapturer", _Camera), patch.object(ui, "_ProcessingWorker", _Swap), \
             patch.object(face_analyser, "get_face_analyser"), patch.object(face_swapper, "get_face_swapper"), \
             patch.object(face_swapper, "get_occluders"), patch.object(face_swapper, "keep_live_choices"):
            return _call("start")

    def test_only_who_knows_the_token_is_answered(self):
        address, _slash, _token = _DOOR.rpartition("/")
        self.assertEqual(_ask("state", door=address + "/not-the-token")[0], 404)
        self.assertEqual(_ask("call", {"do": "reset"}, door=address + "/not-the-token")[0], 404)
        port = address.rpartition(":")[2]  # the right token under another name: a web page elsewhere, pointed here
        self.assertEqual(_ask("state", door=f"http://localhost:{port}/{_token}")[0], 404)
        code, state = _ask("state")
        self.assertEqual((code, state["ready"]), (200, True))

    def test_a_setting_changed_in_the_app_is_the_window_s_own(self):
        code, state = _call("set", name="sw_mirror", value=True)
        self.assertEqual(code, 200)
        self.assertTrue(modules.globals.live_mirror)
        self.assertTrue(_option(state, "sw_mirror")["value"])  # the answer is the state after the click
        with open(ui.SETTINGS_FILE) as handle:
            self.assertTrue(json.load(handle)["live_mirror"])  # saved as the window saves it
        _call("set", name="cb_resolution", value=0)
        self.assertEqual(tuple(modules.globals.capture_resolution), (640, 480))
        _call("set", name="s_transparency", value=50)
        self.assertEqual(modules.globals.opacity, 0.5)
        code, state = _call("reset")  # "Back to recommended settings", on widgets the window builds anew
        self.assertEqual((modules.globals.live_mirror, tuple(modules.globals.capture_resolution), modules.globals.opacity),
                         (False, (1280, 720), 1.0))
        self.assertFalse(state["changed"])

    def test_nonsense_is_refused_and_changes_nothing(self):
        before = _ask("state")[1]["options"]
        for said in ({"do": "set", "name": "sw_map_faces", "value": True},   # not offered by the app
                     {"do": "set", "name": "__class__", "value": 1},
                     {"do": "set", "name": "cb_resolution", "value": 99},
                     {"do": "set", "name": "cb_resolution", "value": True},
                     {"do": "set", "name": "sw_mirror", "value": "yes"},
                     {"do": "set", "name": "s_sharpness", "value": "3"},
                     {"do": "_on_reset"}, {"do": "photos", "paths": "face.png"}, {"do": "target"}, {}):
            code, answer = _ask("call", said)
            self.assertEqual(code, 400, said)
            self.assertTrue(answer["error"], said)
        self.assertEqual(_ask("call", b"not json")[0], 400)
        self.assertEqual(_ask("call", b"[1]")[0], 400)
        self.assertEqual(_ask("state")[1]["options"], before)
        _call("set", name="s_sharpness", value=9999)  # a slider keeps to its own range
        self.assertEqual(modules.globals.sharpness, 5.0)

    def test_a_file_that_is_no_photo_is_refused_and_the_photo_chosen_stays(self):
        photo = os.path.join(os.getcwd(), "kept.png")
        cv2.imwrite(photo, np.full((40, 40, 3), 90, np.uint8))
        self.assertEqual(_call("photos", paths=[photo])[1]["photos"], [photo])
        code, said = _call("photos", paths=[__file__])  # dropped on step 1: the window would take it as "no photo"
        self.assertEqual(code, 400)
        self.assertIn("not a photo", said["error"])
        self.assertEqual(_call("target", path=__file__)[0], 400)
        broken = os.path.join(os.getcwd(), "broken.png")  # a photo by its name, cut off on its way here
        with open(broken, "wb") as file:
            file.write(b"not a picture")
        code, state = _call("photos", paths=[broken])
        self.assertEqual((code, state["photos"]), (200, [photo]))
        self.assertEqual(state["status"], "That photo could not be opened. Choose another one.")  # and the app hears why

    def test_a_paid_start_is_only_the_one_the_person_agreed_to(self):
        # The app asks with the price, then clicks. A change of model or limit that was still on its way when it
        # asked is in by the time the click runs, and must not start at a price nobody saw.
        self.addCleanup(lambda: _call("reset"))
        cloud_ = _call("set", name="cb_cloud", value=1)[1]["cloud"]
        self.assertTrue(cloud_["model"])
        with patch.object(ui._MAIN.btn_live, "click") as start:  # the click itself: nothing is started here
            for agreed in ({}, {"cloud": "another-model", "minutes": cloud_["minutes"]},
                           {"cloud": cloud_["model"], "minutes": cloud_["minutes"] + 1}):
                code, said = _call("start", **agreed)
                self.assertEqual(code, 400, agreed)
                self.assertIn("Click Start again", said["error"])
            start.assert_not_called()
            self.assertEqual(_call("start", cloud=cloud_["model"], minutes=cloud_["minutes"])[0], 200)
            start.assert_called_once()
            _call("set", name="cb_cloud", value=0)
            self.assertEqual(_call("start", cloud=cloud_["model"], minutes=cloud_["minutes"])[0], 400)  # agreed to pay; it is free now: ask again
            start.assert_called_once()

    def test_the_app_shows_the_window_s_own_words(self):
        main, state = ui._MAIN, _ask("state")[1]
        mask = _option(state, "sw_occlusion")
        self.assertEqual((mask["kind"], mask["label"], mask["card"]),
                         ("switch", main.sw_occlusion._checkbox.text(), "Face and picture"))
        self.assertIn("Leave on", mask["help"])
        smooth = _option(state, "cb_smooth")
        self.assertEqual((smooth["choices"], smooth["value"], smooth["label"]),
                         (["Automatic", "Always on", "Off"], 0, "Smooth mode"))
        mouth = _option(state, "s_mouth")
        self.assertEqual((mouth["min"], mouth["max"], mouth["value"]), (0, 100, 0))
        self.assertTrue(all(option["label"] or option["name"] == "cb_camera" for option in state["options"]))
        # "A different face for each person" needs a chooser window: not offered, and off though it was saved on.
        self.assertNotIn("sw_map_faces", [option["name"] for option in state["options"]])
        self.assertFalse(modules.globals.map_faces)

    def test_the_model_and_what_a_cloud_model_does_not_use(self):
        self.addCleanup(lambda: _call("reset"))
        state = _ask("state")[1]
        # The card "Model", in its order; and what the app's line under the three steps is made of.
        self.assertEqual([(o["name"], o["card"]) for o in state["options"] if o["card"] == "Model"],
                         [("cb_cloud", "Model"), ("cb_swap_model", "Model"), ("cb_cloud_minutes", "Model")])
        face = _option(state, "cb_swap_model")
        self.assertEqual((face["choices"][face["value"]], state["cloud"]["model"]), ("Auto", ""))
        self.assertIn("inswapper_128", face["help"])
        self.assertEqual(state["notes"], {})  # the swap is on this computer: every card is used
        self.assertTrue(_option(state, "cb_smooth")["enabled"] and _option(state, "sw_show_fps")["enabled"])

        state = _call("set", name="cb_cloud", value=1)[1]
        model = state["cloud"]["model"]
        self.assertTrue(model)
        self.assertEqual((state["cloud"]["name"], state["cloud"]["per_minute"]),
                         (cloud.MODELS[model]["name"], cloud.per_minute(model)))
        self.assertFalse(_option(state, "cb_smooth")["enabled"] or _option(state, "sw_show_fps")["enabled"])
        for name in ("cb_camera", "sw_virtual_camera", "sw_mirror", "cb_resolution", "sw_occlusion", "s_sharpness",
                     "sw_keep_fps", "cb_cloud", "cb_cloud_minutes"):
            self.assertTrue(_option(state, name)["enabled"], name)
        picture, tuning = _option(state, "sw_mirror")["card"], _option(state, "s_sharpness")["card"]
        self.assertEqual(set(state["notes"]), {picture, tuning})
        self.assertTrue(all("cloud model" in note for note in state["notes"].values()))
        self.assertEqual(_call("set", name="sw_show_fps", value=True)[0], 400)  # switched off: refused

        state = _call("set", name="cb_cloud", value=0)[1]
        self.assertEqual(state["notes"], {})
        self.assertTrue(_option(state, "cb_smooth")["enabled"] and _option(state, "sw_show_fps")["enabled"])

    def test_a_cloud_model_chosen_while_the_webcam_on_this_computer_is_on_waits_for_the_next_start(self):
        self.addCleanup(lambda: _call("reset"))
        self.addCleanup(lambda: _call("stop"))
        self.assertTrue(self._live()[1]["live"])
        state = _call("set", name="cb_cloud", value=1)[1]
        self.assertTrue(state["cloud"]["next_start"])  # the model line says so
        # The swap on screen still reads them until Stop.
        self.assertTrue(_option(state, "cb_smooth")["enabled"] and _option(state, "sw_show_fps")["enabled"])
        state = _call("stop")[1]
        self.assertFalse(state["cloud"]["next_start"])
        self.assertFalse(_option(state, "cb_smooth")["enabled"] or _option(state, "sw_show_fps")["enabled"])

    def test_the_preview_window_is_not_named(self):
        ui.update_status("The webcam is on. Close the preview window to stop.")
        _APP.processEvents()
        self.assertEqual(_ask("state")[1]["status"], "The webcam is on. Click Stop to end it.")
        code, state = _call("set", name="cb_cloud", value=1)
        self.assertEqual(code, 200)
        self.assertGreater(state["cloud"]["per_minute"], 0)
        self.assertIn("$0.10 a minute", state["cloud"]["info"])
        self.assertIn("until you click Stop", state["cloud"]["info"])
        self.assertNotIn("preview window", json.dumps(state))

    def test_the_face_photo_is_kept_and_shown_small_and_upright(self):
        photo = os.path.join(os.getcwd(), "tall.png")
        cv2.imwrite(photo, np.full((1200, 600, 3), (10, 200, 10), np.uint8))
        code, state = _call("photos", paths=[photo, os.path.join(os.getcwd(), "missing.png")])
        self.assertEqual((code, state["photos"]), (200, [photo]))
        code, jpeg = _ask("photo/source")
        shown = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual((code, shown.shape), (200, (512, 256, 3)))
        self.assertGreater(int(shown[256, 128, 1]), 150)  # the photo, not something else
        self.assertEqual(_ask("photo/target")[0], 404)     # none chosen
        self.assertEqual(_ask("photo/../../etc/passwd")[0], 404)  # only those two

    def test_start_shows_the_live_picture_and_stop_ends_it(self):
        code, state = self._live()
        self.assertEqual((code, state["live"]), (200, True))
        preview = ui._WEBCAM_PREVIEW
        part = {}

        def watch():
            with urllib.request.urlopen(f"{_DOOR}/live.mjpg", timeout=20) as stream:
                self.assertIn("multipart/x-mixed-replace", stream.headers["Content-Type"])
                part["head"] = stream.readline() + stream.readline() + stream.readline()
                sent = b""
                while b"\r\n--picture\r\n" not in sent:  # a picture comes with the heading of the next one:
                    sent += stream.read1(65536)             # a browser shows it at once, not one picture late
                part["jpeg"] = sent.split(b"\r\n--picture\r\n")[0]
                part["watched"] = _ask("state")[1]["watched"]  # the app asks for the picture again when nobody reads it
                part["rest"] = stream.read()  # ends when the webcam is stopped

        watcher = threading.Thread(target=watch)
        watcher.start()
        picture = np.zeros((48, 64, 3), np.uint8)
        picture[:, 32:] = (0, 0, 255)  # red on the right
        until = time.monotonic() + 20
        while "jpeg" not in part and time.monotonic() < until:  # the swap's pictures, as its thread would hand them on
            try:
                preview._processed_queue.put_nowait(picture)
            except Exception:
                pass
            _APP.processEvents()
            time.sleep(0.01)
        self.assertEqual(part["head"], b"--picture\r\nContent-Type: image/jpeg\r\n\r\n")
        self.assertTrue(part["watched"])
        shown = cv2.imdecode(np.frombuffer(part["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(shown.shape, (48, 64, 3))  # the picture as it was made, not fitted to a window
        self.assertGreater(int(shown[24, 48, 2]), 200)
        self.assertLess(int(shown[24, 16, 2]), 50)
        code, state = _call("stop")
        self.assertEqual((code, state["live"], state["status"]), (200, False, "The webcam is off."))
        self.assertIsNone(ui._WEBCAM_PREVIEW)
        _while_qt_runs(watcher.join)
        self.assertIn("rest", part)  # the stream ended with the webcam
        self.assertFalse(_ask("state")[1]["watched"])
        # Asked for while the webcam is off: nothing, and never the last picture of the start before.
        with urllib.request.urlopen(f"{_DOOR}/live.mjpg", timeout=20) as stream:
            self.assertEqual(stream.read(), b"")

    def test_a_start_without_a_face_photo_says_what_is_missing(self):
        with patch.object(ui, "VideoCapturer", side_effect=AssertionError("the camera was opened")):
            code, state = _call("start")
        self.assertEqual((code, state["live"]), (200, False))
        self.assertEqual(state["status"], "Choose a face photo first (step 1).")

    def test_nothing_starts_while_a_file_is_being_swapped(self):
        ui._MAIN._set_busy(True)
        self.addCleanup(ui._MAIN._set_busy, False)
        time.sleep(0.6)  # the engine looks at the window twice a second
        _APP.processEvents()
        self.assertTrue(_ask("state")[1]["busy"])
        with patch.object(ui, "_open_webcam_preview", side_effect=AssertionError("started")):
            for do in ("start", "reset", "photos"):
                code, answer = _call(do, paths=["face.png"])
                self.assertEqual((code, answer["error"]), (400, "Wait until the file is saved."))

    def test_the_app_reads_the_licence_in_the_state_also_before_the_window_exists(self):
        with patch.object(engine, "_STATE", {"ready": False}):
            state = _ask("state")[1]
        self.assertEqual(state["licence"], licence.status())  # tests/licensed.py: "licensed"
        self.assertEqual((state["licence"]["buy"], state["licence"]["help"]), (licence.BUY, licence.HELP))

    def test_a_code_and_try_again_are_answered_at_once_while_busy_or_loading(self):
        # The window's buttons are off while a file is swapped; the code is no button of it, and goes to
        # licence.enter at once, never waiting for a click still being worked on or for the models to load.
        ui._MAIN._set_busy(True)
        self.addCleanup(ui._MAIN._set_busy, False)
        with patch.object(licence, "enter") as enter, patch.object(licence, "retry") as retry:
            code, state = _call("code", value="ABCDE-FGHIJ-KLMNP-QRSTV")
            self.assertEqual((code, state["licence"]["state"]), (200, "licensed"))
            enter.assert_called_once_with("ABCDE-FGHIJ-KLMNP-QRSTV")
            self.assertEqual(_call("retry")[0], 200)
            retry.assert_called_once_with()
            with engine._ONE_AT_A_TIME:  # a click still on its way: the window's thread is taken
                self.assertEqual(_call("code", value="2")[0], 200)
            with patch.object(engine, "_CALLER", None):  # still loading: the window does not exist yet
                self.assertEqual(_call("code", value="3")[0], 200)
                self.assertEqual(_call("retry")[0], 200)
                self.assertEqual(_call("reset")[0], 503)
            self.assertEqual(enter.call_count, 3)
            for value in (None, 7, ["ABCDE"], {"code": "ABCDE"}, "A" * 65):  # a string of at most 64 characters
                code, said = _call("code", value=value)
                self.assertEqual((code, said["error"]), (400, licence.REFUSED["unknown_code"]), value)
            self.assertEqual(enter.call_count, 3)

    def test_quitting_lets_the_camera_go_and_saves(self):
        self.assertTrue(self._live()[1]["live"])
        modules.globals.camera_name = "Camera 0"
        os.remove(ui.SETTINGS_FILE)  # as saved when the photo was chosen
        with patch.object(ui, "_APP", Mock()) as app:
            _call("quit")
        self.assertIsNone(ui._WEBCAM_PREVIEW)  # closed, which ends a cloud session too
        app.quit.assert_called_once()
        with open(ui.SETTINGS_FILE, encoding="utf-8") as file:
            self.assertEqual(json.load(file)["camera_name"], "Camera 0")

    def test_when_the_app_is_gone_everything_is_ended(self):
        def gone():  # the pipe from the app, with the app's end of it closed
            ours, theirs = os.pipe()
            os.close(theirs)
            return ours

        # The watchdog is stood in for: the real one would end the test run 40 seconds later.
        with patch.object(engine, "_quit") as quit_, patch.object(engine.threading, "Timer") as watchdog:
            _while_qt_runs(lambda: engine._until_the_app_is_gone(gone()))
        quit_.assert_called_once()
        watchdog.assert_called_once_with(engine.QUIT_WAIT_S, engine._leave, [1])  # if the window never answers
        watchdog.return_value.start.assert_called_once()
        # While the models are still loading there is nothing to end: it just stops.
        with patch.object(engine, "_CALLER", None), patch.object(os, "_exit", side_effect=SystemExit) as exit_:
            with self.assertRaises(SystemExit):
                engine._until_the_app_is_gone(gone())
        exit_.assert_called_once_with(0)

    def test_a_program_started_while_waiting_on_the_app_does_not_inherit_its_pipe(self):
        # On Windows git and ffmpeg hung at their start, and the engine with them: they inherited the pipe
        # that a thread here was reading. So the pipe is moved away and the standard input left empty.
        import subprocess
        import threading
        before, (ours, theirs) = os.dup(0), os.pipe()
        try:
            os.dup2(ours, 0)  # as the app starts this program: its pipe is the standard input
            os.close(ours)
            pipe = engine._own_the_pipe()
            self.assertFalse(os.get_inheritable(pipe))
            self.assertEqual(os.read(0, 1), b"")  # the standard input is empty now
            waiting = threading.Thread(target=os.read, args=[pipe, 1], daemon=True)
            waiting.start()
            done = subprocess.run([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"],
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(done.stdout.strip(), "''")
            os.write(theirs, b"x")  # and the pipe still reaches the thread that waits on it
            waiting.join(10)
            self.assertFalse(waiting.is_alive())
        finally:
            os.dup2(before, 0)
            for fd in (before, theirs):
                os.close(fd)

    def test_a_sudden_end_clears_its_model_copies_from_the_temp_folder(self):
        # onnxruntime only clears them at an orderly end: a killed run left over 1 GB behind each time
        mine, other = f"onnxruntime-AB12-{os.getpid()}-00FF", f"onnxruntime-AB12-{os.getpid() + 1}-00FF"
        with tempfile.TemporaryDirectory() as folder, patch.object(engine.tempfile, "gettempdir", return_value=folder), \
             patch.object(os, "_exit") as exit_:
            for name in (mine, mine + ".mlmodelc", other):
                os.makedirs(os.path.join(folder, name, "weights"))
            open(os.path.join(folder, mine + ".model.mlmodel"), "w").close()
            engine._leave(3)
            self.assertEqual(os.listdir(folder), [other])  # another program's are not this one's to clear
        exit_.assert_called_once_with(3)


class InstallTest(unittest.TestCase):
    """What the app installs by itself has to run without a compiler on the person's computer."""

    def test_the_app_names_the_folder_for_insightface_models(self):
        # a built app keeps everything it downloads in its own folder; the pack is checked and loaded in the same place
        from modules import model_downloader
        with patch.dict(os.environ, {"FACESWAPPER_INSIGHTFACE_ROOT": "/app/folder/insightface"}):
            self.assertEqual(model_downloader.insightface_root(), "/app/folder/insightface")
            with patch.object(model_downloader, "is_present", return_value=True) as present:
                self.assertTrue(model_downloader.ensure_insightface_pack("buffalo_l"))
            self.assertEqual(present.call_args.args[1], os.path.join("/app/folder/insightface", "models", "buffalo_l"))
        with patch.dict(os.environ):
            os.environ.pop("FACESWAPPER_INSIGHTFACE_ROOT", None)
            self.assertEqual(model_downloader.insightface_root(), os.path.join(os.path.expanduser("~"), ".insightface"))

    def test_insightface_without_its_compiled_file_gets_a_stand_in(self):
        # app/build/wheel.mjs builds insightface without the one compiled file, which `import insightface` loads
        name = "insightface.thirdparty.face3d.mesh.cython.mesh_core_cython"
        for compiled, stands_in in ((None, True), ("mesh_core_cython.cpython-312-darwin.so", False),
                                    ("mesh_core_cython.cp312-win_amd64.pyd", False)):
            with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules):
                cython = os.path.join(folder, "thirdparty", "face3d", "mesh", "cython")
                os.makedirs(cython)
                for file in filter(None, ("mesh_core_cython.pyx", "mesh_core.cpp", compiled)):
                    open(os.path.join(cython, file), "w").close()
                sys.modules.pop(name, None)
                found = Mock(origin=os.path.join(folder, "__init__.py"))
                with patch.object(importlib.util, "find_spec", return_value=found):
                    importlib.reload(modules)
                self.assertEqual(name in sys.modules, stands_in, compiled)


if __name__ == "__main__":
    unittest.main()
