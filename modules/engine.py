"""The desktop app's engine: this program's window, without a screen.

The app in app/ starts ``python run.py --engine`` and talks to it over HTTP on
127.0.0.1. Every request is a click on the window of modules.ui, which runs
hidden (Qt's offscreen platform): the app and the window share their checks,
their words and their settings file, so the two cannot drift apart.

    GET  /<token>/state          what the app shows (JSON)
    POST /<token>/call           {"do": ..., ...}: one click; answers the state after it
    GET  /<token>/live.mjpg      the live picture, while the webcam is on
    GET  /<token>/photo/source   the face photo, small (also /photo/target)

ponytail: the app drives the hidden window. If the Qt window is ever retired,
move its handlers into a module without widgets and call that from here.
"""
import faulthandler
import glob
import hmac
import json
import os
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QGroupBox, QLabel

import modules.globals
import modules.ui as ui
from modules import imread_unicode, licence
from modules.utilities import is_image, is_video

# The window's controls the app offers, by their names in MainWindow. Not here:
# "A different face for each person" (sw_map_faces), whose face chooser is a window of its own.
SWITCHES = ("sw_virtual_camera", "sw_occlusion", "sw_many_faces", "sw_mirror", "sw_show_fps", "sw_poisson",
            "sw_keep_fps", "sw_keep_audio", "sw_keep_frames")
MENUS = ("cb_camera", "cb_cloud", "cb_swap_model", "cb_cloud_minutes",  # the last three: the card "Model", in its order
         "cb_smooth", "cb_resolution", "cb_enhancer", "cb_det_size")
SLIDERS = ("s_transparency", "s_sharpness", "s_mouth")
# A request that is one button of the window: pressed only while the window has it enabled.
BUTTONS = {"start": "btn_live", "reset": "btn_reset", "forget": "btn_cloud_forget", "key": "btn_cloud_key",
           "swap": "btn_swap", "random": "btn_random_face", "photos": "btn_select_source",
           "target": "btn_select_target", "save": "btn_start"}
# The licence dialog's requests: no button of the window. Answered at once on the door's thread, so also while a
# file is being swapped, a click is being worked on, or the window does not exist yet (licence.enter and
# licence.retry only start a request in the background).
LICENCE = ("code", "retry")
# The window's words name its preview window; the app has a Stop button instead.
WORDS = (("Close the preview window to stop.", "Click Stop to end it."),
         ("close the preview window, then click Start webcam", "click Stop, then Start webcam"),
         ("until the preview window is closed", "until you click Stop"))
PHOTO_SIDE = 512
QUIT_WAIT_S = 40.0  # ending a cloud session takes up to 10 s, a model that is loading up to 30

_TOKEN = secrets.token_urlsafe(24)
_STATE = {"ready": False}  # replaced whole by _look(), never changed in place: other threads read it
_STATUS = ""               # the window's status line, also while a click is still being worked on
_ONE_AT_A_TIME = threading.Lock()
_FRAME = threading.Condition()
_PICTURE = (0, None)       # (count, the newest live picture)
_WATCHERS = set()          # the readers of the live picture: none while the webcam is on means the app's picture stands still
_CALLER = None
_VERSION = ""
_FFMPEG = False


class _Caller(QObject):
    """Brings a request from the door's thread onto the window's."""

    asked = Signal(object)

    def __init__(self):
        super().__init__()
        self.asked.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, job) -> None:
        job()


def _on_window(work):
    """Runs work() on the window's thread; gives back what it returned, raises what it raised.
    One at a time: a click that loads a model lets Qt run its events meanwhile, and a second
    click arriving inside it would re-enter the loader that holds its lock."""
    done, out = threading.Event(), {}

    def job() -> None:
        try:
            out["value"] = work()
        except Exception as error:
            out["error"] = error
        finally:
            done.set()

    with _ONE_AT_A_TIME:
        _CALLER.asked.emit(job)
        done.wait()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def _describe(name: str) -> dict:
    """One control as the app draws it: the window's own label and help line."""
    widget = getattr(ui._MAIN, name)
    card = widget.parent()
    while card is not None and not isinstance(card, QGroupBox):
        card = card.parent()
    about = {"name": name, "card": card.title() if card else "", "enabled": widget.isEnabled()}
    if name in SWITCHES:
        tip = widget.findChild(QLabel)
        about.update(kind="switch", label=widget._checkbox.text(), help=tip.text() if tip else "",
                     value=widget.isChecked())
    elif name in MENUS:
        about.update(kind="menu", label=widget.accessibleName(), help=widget.accessibleDescription(),
                     choices=[widget.itemText(i) for i in range(widget.count())], value=widget.currentIndex())
    else:
        about.update(kind="slider", label=widget.accessibleName(), help=widget.accessibleDescription(),
                     min=widget.minimum(), max=widget.maximum(), value=widget.value())
    return about


def _look() -> None:
    """Reads what the app shows off the window (on the window's thread)."""
    global _STATE
    from modules import cloud
    g, main, live = modules.globals, ui._MAIN, ui._WEBCAM_PREVIEW
    if main is None:  # the window is gone: the app is ending
        return
    photos = g.source_paths if g.source_paths and g.source_paths[0] == g.source_path else [g.source_path]
    model = g.cloud_model
    _STATE = {
        "ready": True,
        "version": _VERSION,
        "hardware": main._hardware_label.text(),
        "photos": [p for p in photos if p],
        "target": g.target_path or "",
        # _timer: a preview whose camera did not open is on its way out
        "live": live is not None and live.isVisible() and hasattr(live, "_timer"),
        "busy": not main.btn_select_source.isEnabled(),  # a file is being swapped: see MainWindow._set_busy
        "can": {what: getattr(main, button).isEnabled() for what, button in BUTTONS.items()},
        "changed": ui._options_changed(),
        "options": [_describe(name) for name in (*SWITCHES, *MENUS, *SLIDERS)],
        # by card: the line on top of it saying what of it a cloud model does not use, while one is chosen
        "notes": {note.parent().title(): note.text() for note in main._card_notes if not note.isHidden()},
        "cloud": {
            "model": model,
            "name": cloud.MODELS[model]["name"] if model else "",
            "per_minute": cloud.per_minute(model) if model else 0,
            "minutes": g.cloud_minutes,
            "info": main._cloud_info.text(),
            "key_note": main._cloud_key_label.text(),
            "limit_note": main._cloud_limit_label.text(),
            "key_open": main.ed_cloud_key.isEnabled(),
            # chosen while the webcam on this computer is on: used from the next start
            "next_start": bool(live is not None and live.isVisible() and live.cloud_model != model),
        },
        "ffmpeg": _FFMPEG,
    }


def _state() -> bytes:
    # The last three as they are this instant; the licence also before the window exists.
    text = json.dumps({**_STATE, "status": _STATUS, "watched": bool(_WATCHERS), "licence": licence.status()})
    for theirs, ours in WORDS:
        text = text.replace(theirs, ours)
    return text.encode()


def _do(what: str, said: dict) -> None:
    """One click on the window, or one of LICENCE (which needs no window, and may come from another thread)."""
    if what == "code":
        code = said.get("value")
        if not isinstance(code, str) or len(code) > 64:
            raise ValueError(licence.REFUSED["unknown_code"])
        return licence.enter(code)
    if what == "retry":
        return licence.retry()
    main = ui._MAIN
    if what == "stop":
        if ui._WEBCAM_PREVIEW is not None:
            ui._WEBCAM_PREVIEW.close()  # waits for the camera and the swap to stop; a cloud session is ended
            ui.update_status("The webcam is off.")  # a cloud session's "it cost ..." arrives after this, and stays
        return
    if what == "quit":
        return _quit()
    if what == "set":
        name, value = said.get("name"), said.get("value")
        if name not in (*SWITCHES, *MENUS, *SLIDERS):
            raise ValueError("That is not an option of this app.")
        widget = getattr(main, name)
        if not widget.isEnabled():
            raise ValueError("That cannot be changed right now.")
        if name in SWITCHES and isinstance(value, bool):
            widget.setChecked(value)
        elif name in MENUS and type(value) is int and 0 <= value < widget.count():
            widget.setCurrentIndex(value)
        elif name in SLIDERS and type(value) in (int, float):
            widget.setValue(round(value))  # Qt keeps it inside the slider's range
        else:
            raise ValueError("That is not a value this option takes.")
        return
    if what not in BUTTONS:
        raise ValueError("That is not something this app does.")
    if not getattr(main, BUTTONS[what]).isEnabled():
        raise ValueError("Wait until the file is saved." if _STATE.get("busy") else "That cannot be done right now.")
    if what == "start":
        # What the person agreed to pay, checked here on the window's thread: a change of model or limit that was
        # still on its way when the app asked them is in by now, and must not start at a price nobody saw.
        agreed = [said.get("cloud") or "", said.get("minutes") if said.get("cloud") else None]
        chosen = modules.globals.cloud_model or ""
        if agreed != [chosen, modules.globals.cloud_minutes if chosen else None]:
            raise ValueError("The cloud model or its limit changed. Click Start again.")
    if what == "photos":
        paths = said.get("paths")
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise ValueError("No photo was given.")
        if not any(is_image(p) for p in paths):  # the window would take it as "no photo" and drop the one chosen
            raise ValueError("That is not a photo. Choose a jpg, png, webp or bmp file.")
        main.choose_source(paths)
    elif what in ("target", "save"):
        path = said.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("No file was given.")
        if what == "target":
            if not (is_image(path) or is_video(path)):
                raise ValueError("That is not a photo or a video.")
            main.choose_target(path)
        elif not (is_image(modules.globals.target_path) or is_video(modules.globals.target_path)):
            raise ValueError("Choose the photo or video to swap first.")
        else:
            main.save_to(path)
    else:
        if what == "key":
            main.ed_cloud_key.setText(str(said.get("value") or ""))
        getattr(main, BUTTONS[what]).click()


def _quit() -> None:
    ui._close_live_windows()  # the camera is let go; a cloud session is ended and says what it cost
    ui.save_switch_states()
    ui._APP.quit()


def _leave(code: int) -> None:
    """Ends at once. An orderly end clears the copies of the models that onnxruntime keeps in the temp folder for
    Apple's hardware (up to 1.4 GB); this end does not, so they are cleared here. Their names carry this program's number."""
    # ponytail: the temp folder as Python names it; macOS's own is the same unless someone set TMPDIR to another one
    for left in glob.glob(os.path.join(tempfile.gettempdir(), f"onnxruntime-*-{os.getpid()}-*")):
        try:
            (shutil.rmtree if os.path.isdir(left) else os.remove)(left)
        except OSError:
            pass
    os._exit(code)


def _own_the_pipe() -> int:
    """Moves the app's pipe off this program's standard input, which is left empty, and returns the pipe.
    What this program starts (git, ffmpeg) inherits its standard input. On Windows a program that
    inherits a pipe which a thread here is waiting on hangs at its own start, and so does the wait for it:
    the engine never got ready in a checkout, and a video would never have been written."""
    pipe = os.dup(0)  # a copy nothing else inherits
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    return pipe


def _until_the_app_is_gone(pipe: int) -> None:
    """The app holds this program's input open. When that closes (the app quit, or crashed)
    this stops too: a camera, or a paid cloud session, must not run on with nothing to stop it."""
    try:
        while os.read(pipe, 4096):
            pass
    except Exception:
        pass
    if _CALLER is None:
        _leave(0)  # still loading: nothing is on yet
    watchdog = threading.Timer(QUIT_WAIT_S, _leave, [1])
    watchdog.daemon = True
    watchdog.start()
    try:
        _on_window(_quit)
    except Exception:
        _leave(1)


def _photo(path) -> bytes:
    """A photo, or a video's first picture, small and upright, as a JPEG; b"" when it cannot be read."""
    image = None
    if is_image(path):
        image = imread_unicode(path)
    elif is_video(path):
        clip = cv2.VideoCapture(path)
        image = clip.read()[1]
        clip.release()
    if image is None:
        return b""
    fit = PHOTO_SIDE / max(image.shape[:2])
    if fit < 1:
        image = cv2.resize(image, (max(1, round(image.shape[1] * fit)), max(1, round(image.shape[0] * fit))),
                           interpolation=cv2.INTER_AREA)
    done, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return jpeg.tobytes() if done else b""


def _show(picture) -> None:
    """ui.FRAME_SINK: the live picture, in place of the preview window."""
    global _PICTURE
    with _FRAME:
        _PICTURE = (_PICTURE[0] + 1, picture)
        _FRAME.notify_all()


def _said(text: str) -> None:
    global _STATUS
    _STATUS = text


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows the default lets another program listen on the same port

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: nobody else on this port, whatever they ask for
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class _Door(BaseHTTPRequestHandler):
    timeout = 30  # a reader that stopped reading without hanging up: its thread ends instead of waiting for ever

    def log_message(self, *args) -> None:  # nothing of a request is printed: one carries the key
        pass

    def _asked(self) -> str:
        """The request's path behind the token; "" for anyone who does not know the token."""
        token, _slash, rest = self.path.lstrip("/").partition("/")
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return ""  # reached under another name: a web page elsewhere, pointed at this computer
        return rest.partition("?")[0] if hmac.compare_digest(token.encode(), _TOKEN.encode()) else ""

    def _answer(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        what = self._asked()
        if what == "state":
            self._answer(200, _state())
        elif what == "live.mjpg":
            self._live()
        elif what in ("photo/source", "photo/target"):
            jpeg = _photo(modules.globals.source_path if what == "photo/source" else modules.globals.target_path)
            self._answer(200 if jpeg else 404, jpeg, "image/jpeg")
        else:
            self._answer(404, b"{}")

    def do_POST(self) -> None:
        if self._asked() != "call":
            return self._answer(404, b"{}")
        try:
            size = int(self.headers.get("Content-Length") or 0)
            said = json.loads(self.rfile.read(size)) if 0 < size <= 1 << 20 else {}
            if not isinstance(said, dict):
                raise ValueError("Not a request.")
            what = str(said.get("do"))
            if what in LICENCE:
                _do(what, said)
            elif _CALLER is None:
                return self._answer(503, b'{"error": "Still loading."}')
            else:
                _on_window(lambda: (_do(what, said), _look()))
            self._answer(200, _state())
        except ValueError as error:  # also what json.loads raises
            self._answer(400, json.dumps({"error": str(error)}).encode())
        except Exception as error:
            traceback.print_exc()
            self._answer(500, json.dumps({"error": str(error)}).encode())

    def _live(self) -> None:
        """Every live picture as it is made, until the webcam is off or the app stops reading."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=picture")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # each picture leaves at once
        seen = _PICTURE[0]  # only pictures made from now on: never the last one of an earlier start
        part = heading = b"--picture\r\nContent-Type: image/jpeg\r\n\r\n"
        _WATCHERS.add(self)
        try:
            while ui._WEBCAM_PREVIEW is not None:
                with _FRAME:
                    if not _FRAME.wait_for(lambda: _PICTURE[0] != seen, timeout=0.5):
                        continue
                    seen, picture = _PICTURE
                done, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if done:
                    # The next picture's heading goes out with each picture: a browser shows a picture only once
                    # it has seen where it ends, and would otherwise show every one a picture late.
                    self.wfile.write(part + jpeg.tobytes() + b"\r\n" + heading)
                    part = b""
        except OSError:
            pass  # the app stopped reading, or stalled for longer than this waits (_Door.timeout)
        finally:
            _WATCHERS.discard(self)


def open_door() -> str:
    """Starts answering on 127.0.0.1 and prints where, for the app that started this program."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # nothing of the window ever shows
    server = _Server(("127.0.0.1", 0), _Door)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=_until_the_app_is_gone, args=[_own_the_pipe()], daemon=True).start()
    stuck = float(os.environ.get("FACESWAPPER_ENGINE_STUCK_S") or 0)
    if stuck:  # a test on a machine nobody can look into: where every thread is, if this is still loading by then
        faulthandler.dump_traceback_later(stuck, file=sys.stderr)
    address = f"http://127.0.0.1:{server.server_address[1]}/{_TOKEN}"
    print(f"ENGINE {address}", flush=True)
    return address


def attach() -> None:
    """Once the window exists (ui.init): requests become clicks on it."""
    global _CALLER, _VERSION, _FFMPEG
    if modules.globals.map_faces:
        ui._MAIN.sw_map_faces.setChecked(False)  # Start would open its face chooser, which nobody could see
    _VERSION, _FFMPEG = ui.build_label(), bool(shutil.which("ffmpeg"))
    ui.FRAME_SINK = _show
    ui._BRIDGE.statusChanged.connect(_said)
    caller = _Caller()
    timer = QTimer(caller)  # what changes by itself: a session that ended, a file that is saved, a key that was checked
    timer.timeout.connect(_look)
    timer.start(500)
    _look()
    _CALLER = caller
    faulthandler.cancel_dump_traceback_later()
