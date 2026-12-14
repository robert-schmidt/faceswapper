"""PySide6 UI for Deep-Live-Cam.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
    check_and_ignore_nsfw(target, destroy=None) -> bool
"""

from __future__ import annotations

import copy
import os
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QEvent,
    QEventLoop,
    QObject,
    QThread,
    QTimer,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    bare_forehead,
    detect_many_faces_fast,
    detect_one_face_fast,
    ensure_landmarks,
    get_one_face,
    get_source_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    reset_face_analyser,
    simplify_maps,
)
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules.processors.frame.core import get_frame_processors_modules
from modules.utilities import (
    has_image_extension,
    is_image,
    is_video,
)
from modules import imread_unicode, licence
from modules.video_capture import VideoCapturer

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

import json


# ─── constants ────────────────────────────────────────────────────────────

ROOT_HEIGHT = 820
ROOT_WIDTH = 640

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = 720
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = 870
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_SIZE = 100
SOURCE_TARGET_PREVIEW_SIZE = 200


# ─── modern dark stylesheet ───────────────────────────────────────────────

QSS = """
QMainWindow, QDialog { background-color: #1e1e1e; color: #e6e6e6; }
QWidget { color: #e6e6e6; font-family: "Segoe UI", "SF Pro Display", "Helvetica Neue", Arial, sans-serif; font-size: 11pt; }

QGroupBox {
    background-color: #262626;
    border: 1px solid #333333;
    border-radius: 10px;
    margin-top: 14px;
    padding-top: 18px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    color: #9ec5ff;
}

QPushButton {
    background-color: #2d6cdf;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
}
QPushButton:hover  { background-color: #3a7af0; }
QPushButton:pressed{ background-color: #1d57c2; }
QPushButton:disabled { background-color: #444; color: #888; }
QPushButton#secondary {
    background-color: #3a3a3a;
}
QPushButton#secondary:hover { background-color: #4a4a4a; }
QPushButton#danger { background-color: #c2412d; }
QPushButton#danger:hover  { background-color: #d8523c; }

QComboBox {
    background-color: #2a2a2a;
    border: 1px solid #404040;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}
QComboBox:hover { border-color: #2d6cdf; }
QLineEdit {
    background-color: #2a2a2a;
    border: 1px solid #404040;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}
QLineEdit:focus { border-color: #2d6cdf; }
QComboBox QAbstractItemView {
    background-color: #2a2a2a;
    selection-background-color: #2d6cdf;
    border: 1px solid #404040;
}

QCheckBox {
    spacing: 8px;
    padding: 4px 0;
}
QCheckBox::indicator {
    width: 36px; height: 18px;
    border-radius: 9px;
    background-color: #3a3a3a;
}
QCheckBox::indicator:checked {
    background-color: #2d6cdf;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #3a3a3a;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    width: 16px; height: 16px;
    margin: -5px 0;
    border-radius: 8px;
    border: 1px solid #cccccc;
}
QSlider::sub-page:horizontal {
    background: #2d6cdf;
    border-radius: 3px;
}

QLabel#imageDrop {
    background-color: #2a2a2a;
    border: 2px dashed #444;
    border-radius: 8px;
}
QLabel#statusLabel {
    color: #b9b9b9;
    font-size: 10pt;
    font-style: italic;
}
QLabel#help {
    color: #9a9a9a;
    font-size: 9pt;
}
QPushButton#primary {
    font-size: 13pt;
    padding: 12px 16px;
}
QLabel#linkLabel {
    color: #6ea8ff;
    text-decoration: underline;
}

QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }

QFrame#card {
    background-color: #262626;
    border-radius: 10px;
}
"""


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_PREVIEW: Optional["PreviewWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
# Given each live picture in place of the preview window, when set (modules.engine: the desktop app shows it).
FRAME_SINK: Optional[Callable] = None
# How long to wait quietly for a live-preview worker to notice the stop flag
# before saying so. Shutdown then keeps waiting: it has to finish.
WORKER_SHUTDOWN_GRACE_MS = 30000
# How long the face may go undetected before the live preview drops the last
# async swap result. A short detector miss keeps it, so the swap resumes at
# once instead of showing the real face for a whole inference.
ASYNC_SWAP_FACE_LOSS_GRACE_S = 0.5
# With the occlusion mask on, how long the live preview keeps swapping at the
# last known face position after the detector loses the face. A hand over the
# face hides it from the detector; without this the swap drops out and the
# real face shows in whatever the hand leaves uncovered. The mask only lets
# the swap through where it sees face, so holding over a hand (or over the
# background, once the person has left) paints nothing.
# ponytail: fixed hold at a stale position; a face tracker if heads move a lot
# while covered.
OCCLUDED_FACE_HOLD_S = 2.0
# Live looks for the face again once its last look is this old, counted in
# camera time, and on every frame while it is ahead of the camera (then the
# look costs nothing). In between, the face is carried on at the speed it was
# last seen moving (_carried_on), so the swap is not drawn where the face was.
# Counting frames instead (every 2nd at 30 fps, every 5th at 60) drew it up to
# a second behind a moving head on a machine doing 5 frames a second.
DETECT_EVERY_S = 0.05
# A face is carried on only from two looks at most this far apart, and at most
# this far ahead: beyond that a head has had time to do something else.
CARRY_MAX_GAP_S = 0.25
CARRY_MAX_LEAD_S = 0.12
# One failed camera read (a USB hiccup) does not end Live; this long without
# a picture does, with a message instead of the window just closing.
CAMERA_SILENCE_S = 2.0
_MAPPER: Optional["MapperDialog"] = None
_LIVE_MAPPER: Optional["LiveMapperDialog"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


# Preserve original cwd state for file dialogs.
_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

# QFileDialog filter strings, built from the canonical extension sets in
# globals so every dialog stays in sync (no hand-copied lists to drift).
_IMAGE_FILE_FILTER = "Images (" + " ".join(
    f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS
) + ")"
_MEDIA_FILE_FILTER = "Media (" + " ".join(
    f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS)
) + ")"
_VIDEO_FILE_FILTER = "Videos (" + " ".join(
    f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS
) + ")"


# ─── image utilities ─────────────────────────────────────────────────────


def fit_image_to_size(image, width: int, height: int):
    """BGR ndarray → BGR ndarray scaled to fit within (width, height)."""
    if width is None and height is None or width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    ratio_w = width / w
    ratio_h = height / h
    ratio = min(ratio_w, ratio_h)
    new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    return gpu_resize(image, dsize=new_size)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Zero-copy BGR ndarray → QPixmap."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _pil_to_qpixmap(image: Image.Image) -> QPixmap:
    """PIL.Image → QPixmap."""
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def render_image_preview(image_path: str, size: Tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return _pil_to_qpixmap(image)


def render_video_preview(
    video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> Optional[QPixmap]:
    capture = cv2.VideoCapture(video_path)
    try:
        if frame_number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        has_frame, frame = capture.read()
        if not has_frame:
            return None
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.fit(image, size, Image.LANCZOS)
        return _pil_to_qpixmap(image)
    finally:
        capture.release()


# ─── persistence ─────────────────────────────────────────────────────────


# In the working folder, which is the app's own: the README and run-cuda.bat start it there.
SETTINGS_FILE = "switch_states.json"
# 2: Smooth mode has an Automatic. A file from before it holds False for "never
# touched", which is read as Automatic.
SETTINGS_VERSION = 2
_SWITCHES = ("keep_fps", "keep_audio", "keep_frames", "many_faces", "map_faces", "poisson_blend",
             "nsfw_filter", "live_mirror", "show_fps", "occlusion_mask", "virtual_camera", "show_more")
_SMOOTH_CHOICES = ("auto", True, False)  # globals.live_async_swap, in the menu's order
# A set-up, not options: "Back to recommended settings" leaves these alone.
_SET_UP = ("virtual_camera", "show_more", "camera_name")
# What "Back to recommended settings" puts back: the values this app ships with.
_DEFAULTS = {
    key: copy.deepcopy(getattr(modules.globals, key))
    for key in (*_SWITCHES, "live_async_swap", "fp_ui", "capture_resolution", "det_size",
                "swap_model", "tuned", "camera_name", "cloud_model", "cloud_minutes")
}


def save_switch_states():
    g = modules.globals
    photos = g.source_paths if g.source_paths and g.source_paths[0] == g.source_path else [g.source_path]
    state = {key: getattr(g, key) for key in _SWITCHES}
    state.update(
        settings=SETTINGS_VERSION,
        live_async_swap=g.live_async_swap,
        fp_ui=g.fp_ui,
        capture_resolution=list(g.capture_resolution),
        det_size=g.det_size,
        swap_model=g.swap_model,
        camera_name=g.camera_name,
        cloud_model=g.cloud_model,      # which model; the key is in the keychain (modules.cloud), never here
        cloud_minutes=g.cloud_minutes,
        source_paths=[p for p in photos if p],  # so the next start needs only the webcam button
        tuned=dict(g.tuned),  # a copy: Live's thread adds to it
    )
    try:
        text = json.dumps(state)  # before the file is touched: a failure must not empty it
        with open(SETTINGS_FILE + ".tmp", "w") as f:
            f.write(text)
        os.replace(SETTINGS_FILE + ".tmp", SETTINGS_FILE)
    except (OSError, TypeError, ValueError):
        pass


def load_switch_states():
    """Saved settings over the defaults. A value that is missing, or not one
    the window could have saved, leaves the default in place: a hand-edited or
    damaged file must not push a bad value into cv2 or insightface."""
    g = modules.globals
    # The window's own default, not argparse's False for a flag that was not given:
    # a new install then equals "Back to recommended settings". A saved value wins below.
    g.keep_fps = g.keep_fps or _DEFAULTS["keep_fps"]
    try:
        with open(SETTINGS_FILE, "r") as f:
            state = json.load(f)
    except (OSError, ValueError):
        return
    if not isinstance(state, dict):
        return
    for key in _SWITCHES:
        if isinstance(state.get(key), bool):
            setattr(g, key, state[key])
    version = state.get("settings")
    smooth = state.get("live_async_swap")
    if smooth is False and not (isinstance(version, int) and version >= 2):
        smooth = "auto"
    if isinstance(smooth, (bool, str)) and smooth in _SMOOTH_CHOICES:
        g.live_async_swap = smooth
    if isinstance(state.get("fp_ui"), dict):
        g.fp_ui = {key: bool(state["fp_ui"].get(key, on)) for key, on in g.fp_ui.items()}
    # Mouth mask always starts disabled (slider at 0) on launch,
    # regardless of what was saved — enable it explicitly each session.
    g.mouth_mask_size = 0.0
    g.mouth_mask = False
    g.show_mouth_mask_box = False
    res = state.get("capture_resolution")
    if isinstance(res, (list, tuple)) and len(res) == 2:
        try:
            w, h = int(res[0]), int(res[1])
            if w > 0 and h > 0:
                g.capture_resolution = (w, h)
        except (TypeError, ValueError):
            pass
    if state.get("det_size") in (160, 320, 640):
        g.det_size = int(state["det_size"])
    from modules.processors.frame.face_swapper import SWAP_MODEL_CHOICES
    if state.get("swap_model") in SWAP_MODEL_CHOICES:
        g.swap_model = state["swap_model"]
    if isinstance(state.get("tuned"), dict):
        # Over the file: what this run has decided already (preload_models runs
        # between core's load and the window's).
        g.tuned = {**{key: on for key, on in state["tuned"].items() if isinstance(on, bool)}, **g.tuned}
    if isinstance(state.get("camera_name"), str):
        g.camera_name = state["camera_name"]
    from modules import cloud
    if state.get("cloud_model") in ("", *cloud.MODELS):
        g.cloud_model = state["cloud_model"]
    if state.get("cloud_minutes") in cloud.MINUTES:
        g.cloud_minutes = int(state["cloud_minutes"])
    photos = state.get("source_paths")
    if g.source_path is None and isinstance(photos, list):  # a photo given on the command line wins
        photos = [p for p in photos if isinstance(p, str) and is_image(p)]
        if photos:
            g.source_path, g.source_paths = photos[0], photos


def _options_changed() -> bool:
    """Whether an option under More options differs from the recommended one."""
    g = modules.globals
    return (any(g.fp_ui.values()) or g.opacity != 1.0 or g.sharpness != 0.0
            or any(getattr(g, key) != value for key, value in _DEFAULTS.items()
                   if key not in (*_SET_UP, "tuned", "fp_ui")))


# ─── thread-safe status bridge ───────────────────────────────────────────


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


class _Job(QObject):
    """Brings a background job's result back to the UI thread."""

    done = Signal(object)

    def __init__(self, then: Callable):
        super().__init__()
        self._then = then
        self.done.connect(self._finish, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _finish(self, result) -> None:
        _JOBS.discard(self)
        self._then(result)


_JOBS: set = set()  # keeps each _Job alive until its result is back


def _in_background(work: Callable, then: Callable = lambda _result: None) -> None:
    """Runs work() off the UI thread, then then(result) on it.

    Rendering a video takes minutes. On the UI thread, Windows marks the window
    "Not Responding" after 5 s and offers to close it, which kills the render.
    work() reaches the UI only through update_status, which is thread-safe.
    """
    job = _Job(then)
    _JOBS.add(job)

    def run() -> None:
        result = None
        try:
            result = work()
        except Exception as error:
            traceback.print_exc()
            update_status(f"Processing failed: {error}")
        finally:  # also after a BaseException (a SystemExit, a licence.Over): the window must not stay busy
            job.done.emit(result)

    threading.Thread(target=run, daemon=True).start()


# ─── public API ──────────────────────────────────────────────────────────


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        # On UI thread — flush events so the user sees the update during
        # long synchronous loads. Not clicks: a second click on Live while
        # the models load would re-enter the loader that holds its lock and
        # hang the app for good. Qt delivers them once the handler returns.
        _APP.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)


def _refused() -> bool:
    """True, having said why on the status line, while the trial or the licence lets nothing start."""
    if not licence.locked():
        return False
    update_status(licence.status()["message"])
    return True


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    try:
        from modules.predicter import predict_frame, predict_image, predict_video
    except ImportError as error:
        # The filter needs a Keras backend, which requirements.txt leaves out.
        # The filter was asked for, so skip the work rather than run unfiltered.
        update_status(
            f"The NSFW filter needs PyTorch: run  venv\\Scripts\\python -m pip install torch  "
            f"(Mac/Linux: venv/bin/python -m pip install torch), or turn the filter off. ({error})"
        )
        return True

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


# ─── camera enumeration (unchanged from tk version) ──────────────────────


def get_available_cameras() -> Tuple[List[int], List[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            if devices:
                return list(range(len(devices))), devices
            return [], ["No cameras found"]
        except Exception as exc:
            print(f"Error detecting cameras: {exc}")
            return [], ["No cameras found"]

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    # Linux probe
    indices: List[int] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No cameras found"])


# ─── main window ─────────────────────────────────────────────────────────


def _make_image_drop(text: str, size: Tuple[int, int]) -> QLabel:
    label = QLabel(text)
    label.setObjectName("imageDrop")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFixedSize(size[0], size[1])
    label.setText(text)
    return label


def _thumbnail(path: Optional[str]) -> Optional[QPixmap]:
    """The small picture of a photo or video; None when it cannot be read (a
    remembered or chosen file may be cut off, or not a picture at all)."""
    try:
        if path and is_image(path):
            return render_image_preview(path, (200, 200))
        if path and is_video(path):
            return render_video_preview(path, (200, 200))
    except Exception:
        pass
    return None


class _WheelNeedsClick:
    """The menus and sliders sit in a page that scrolls: the mouse wheel
    scrolls the page, and changes a setting only once its control was clicked.
    (Without this one notch over 'Face model' starts a 500 MB download.)"""

    def __init__(self, *args):
        super().__init__(*args)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # not by the wheel itself

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()  # on to the page


class _Menu(_WheelNeedsClick, QComboBox):
    pass


class _Slider(_WheelNeedsClick, QSlider):
    pass


class _Switch(QWidget):
    """Toggle with its label and, under it, one plain line saying what it does."""

    toggled = Signal(bool)

    def __init__(self, text: str, initial: bool, tooltip: str = ""):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._checkbox = QCheckBox(text)
        self._checkbox.setChecked(initial)
        self._checkbox.toggled.connect(self.toggled.emit)
        layout.addWidget(self._checkbox)
        if tooltip:
            layout.addWidget(_help(tooltip, indent=44))

    def isChecked(self) -> bool:
        return self._checkbox.isChecked()

    def setChecked(self, value: bool) -> None:
        self._checkbox.setChecked(value)


def _help(text: str, indent: int = 0) -> QLabel:
    """One plain line under a control: what it does, and what to leave it on."""
    label = QLabel(text)
    label.setObjectName("help")
    label.setWordWrap(True)
    label.setContentsMargins(indent, 0, 0, 4)
    return label


def _label(new: str, old: str = "") -> str:
    """A control's plain label. In another language: the translation of the
    label it replaced, where the language file has one."""
    if old and _LANG is not None:
        translated = _LANG._(old)
        if translated != old:
            return translated
    return _(new)


def build_label() -> str:
    """What a report should quote: this app's version, and the commit when it
    runs from a git checkout (the README's install)."""
    label = modules.metadata.version
    try:
        root = os.path.dirname(modules.globals.ROOT_DIR)
        if not os.path.exists(os.path.join(root, ".git")):
            return label  # not a checkout: git is not asked (on a Mac without it, asking opens an install dialog)
        commit = subprocess.run(
            ["git", "-C", root, "log", "-1", "--format=%cd %h", "--date=short"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        if commit:
            label = f"{label} ({commit})"
    except Exception:
        pass  # no git, or not a checkout: the version alone
    return label


def hardware_line() -> str:
    """What runs the swap on this computer: the line to send with a report."""
    from modules.processors.frame import face_swapper
    if modules.globals.cloud_model:
        from modules import cloud
        model = modules.globals.cloud_model
        return (f"Cloud model: {cloud.MODELS[model]['name']} at reactor.inc, about "
                f"${cloud.per_minute(model):.2f} a minute. The swap is not made on this computer.")
    notes = [face_swapper.STATUS_NOTES.get("swap")]
    if modules.globals.occlusion_mask:
        notes.append(face_swapper.STATUS_NOTES.get("mask"))
    line = " | ".join(n for n in notes if n)
    if not line:
        return ""
    if "on CPUExecutionProvider" in line:
        line += (" | No graphics card is in use, so live video will be slow "
                 "(see 'Too slow' in the README).")
    if (modules.globals.live_async_swap == "auto" and face_swapper.live_needs_smooth()
            and not (modules.globals.many_faces or modules.globals.map_faces)):  # those do not use it
        line += " | Smooth mode is on: the swap is too slow here to redraw the face for every picture."
    return _("This computer: ") + line


class MainWindow(QMainWindow):
    def __init__(self, start_cb: Callable, destroy_cb: Callable):
        super().__init__()
        load_switch_states()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb

        self._title = f"{modules.metadata.name} {build_label()}"
        self.setWindowTitle(self._title)
        self.setMinimumWidth(ROOT_WIDTH)
        self._licence_dialog = None
        self._licence_auto = False  # the dialog came up by itself (not by "Enter a code")
        self._build()
        if not modules.globals.engine:  # offscreen there: the desktop app shows the licence, and a modal dialog here would hang it
            self._licence_timer = QTimer(self)
            self._licence_timer.timeout.connect(self._licence_tick)
            self._licence_timer.start(500)

    def _build(self) -> None:
        """(Re)creates the window's content from the settings as they are now."""
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        # All a webcam user needs: a face photo, the camera, one button.
        layout.addWidget(self._build_webcam_card())

        self._status_label = QLabel("")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        status_row = QHBoxLayout()
        status_row.addWidget(self._status_label, 1)
        self.btn_code = QPushButton(_("Enter a code"))
        self.btn_code.setObjectName("secondary")
        self.btn_code.setToolTip(_("Unlock faceswapper with the code you bought."))
        self.btn_code.clicked.connect(lambda: self.open_licence())
        self.btn_code.setVisible(not modules.globals.engine and licence.status()["state"] != "licensed")
        status_row.addWidget(self.btn_code)
        layout.addLayout(status_row)

        # Stays put while the status line above changes: what to send with a report.
        self._hardware_label = QLabel(hardware_line())
        self._hardware_label.setObjectName("help")
        self._hardware_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hardware_label.setWordWrap(True)
        self._hardware_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._hardware_label)

        self.btn_more = QPushButton()
        self.btn_more.setObjectName("secondary")
        self.btn_more.clicked.connect(lambda: self._show_more(not modules.globals.show_more))
        layout.addWidget(self.btn_more)

        # Everything else, out of the way.
        self._more = QWidget()
        column = QVBoxLayout(self._more)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        self.btn_reset = QPushButton(_("Back to recommended settings"))
        self.btn_reset.setObjectName("secondary")
        self.btn_reset.setToolTip(_("Puts every option below back to the setting that works best for most people."))
        self.btn_reset.clicked.connect(self._on_reset)
        column.addWidget(self.btn_reset)
        self._card_notes = []  # "Not used with a cloud model": one line on top of a card, shown while one is chosen
        column.addWidget(self._build_model_card())
        column.addWidget(self._build_picture_card())
        column.addWidget(self._build_sliders_card())
        column.addWidget(self._build_file_card())
        self._show_cloud()  # once every card exists: it switches off what a cloud model does not use
        footer = QLabel(_("Based on Deep-Live-Cam"))
        footer.setObjectName("linkLabel")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.mousePressEvent = lambda _e: webbrowser.open("https://github.com/hacksider/Deep-Live-Cam")
        column.addWidget(footer)
        layout.addWidget(self._more)
        layout.addStretch(1)

        # The whole page scrolls: on a small screen (a 768-px laptop, Windows
        # at 150%) nothing is squeezed and every option can be reached.
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setFrameShape(QFrame.Shape.NoFrame)
        page.setWidget(root)
        self.setCentralWidget(page)
        self._show_more(modules.globals.show_more, save=False)

    def _show_more(self, show: bool, save: bool = True) -> None:
        modules.globals.show_more = show
        self._more.setVisible(show)
        # Options kept from an earlier version are in force while hidden: say so.
        changed = _options_changed()
        self.btn_more.setText(
            _("Fewer options") if show
            else _("More options (some are changed from the recommended settings)") if changed
            else _("More options (not needed for most people)"))
        self.btn_more.setToolTip(
            _("'Back to recommended settings' is in here.") if changed
            else _("Everything here already has the recommended setting."))
        if save:
            save_switch_states()
        # As tall as the page needs, up to what the screen has; the rest scrolls.
        layout = self.centralWidget().widget().layout()
        layout.activate()
        area = self.screen().availableGeometry() if self.screen() else None
        # As wide as the page needs beside its scroll bar, whatever the system's font: no sideways scrolling.
        fit = layout.minimumSize().width() + self.centralWidget().verticalScrollBar().sizeHint().width()
        width = max(self.width(), ROOT_WIDTH, min(fit, area.width()) if area else fit)
        need = max(layout.totalHeightForWidth(width), layout.totalSizeHint().height())
        self.resize(width, min(need, area.height() - 80) if area else need)
        if area and self.isVisible() and self.frameGeometry().bottom() > area.bottom():
            self.move(self.x(), max(area.top(), area.bottom() - self.frameGeometry().height()))  # all of it on screen

    # ── the webcam, all most people need ─────────────────────────────────

    def _build_webcam_card(self) -> QGroupBox:
        card = QGroupBox(_("Webcam"))
        row = QHBoxLayout(card)
        row.setSpacing(20)

        left = QVBoxLayout()
        self.source_label = _make_image_drop(_("Face photo"), (200, 200))
        source = modules.globals.source_path
        thumb = _thumbnail(source)
        if thumb:
            self.source_label.setPixmap(thumb)
        elif source and is_image(source):  # there, but not a picture that opens: not chosen
            modules.globals.source_path, modules.globals.source_paths = None, []
        left.addWidget(self.source_label, alignment=Qt.AlignmentFlag.AlignCenter)
        row.addLayout(left)

        steps = QVBoxLayout()
        steps.setSpacing(6)
        self.btn_select_source = QPushButton("1. " + _label("Choose face photo", "Select a face"))
        self.btn_select_source.setToolTip(
            _("Choose the source face image to swap onto the target. "
              "Pick several photos of the same person (front, turned left and right) "
              "for a closer likeness: their faces are averaged.")
        )
        self.btn_select_source.clicked.connect(self._on_select_source)
        steps.addWidget(self.btn_select_source)
        steps.addWidget(_help(_(
            "A clear photo of the face you want to wear. Two or three photos of the same "
            "person (front, turned left, turned right) look more like them.")))

        camera_row = QHBoxLayout()
        camera_row.addWidget(QLabel("2. " + _label("Camera", "Select Camera:")))
        if not hasattr(self, "_camera_names"):  # asked once: a camera that Live holds may not list again
            self._camera_indices, self._camera_names = get_available_cameras()
        self.cb_camera = _Menu()
        if not self._camera_names or self._camera_names[0] == "No cameras found":
            self.cb_camera.addItem("No cameras found")
            self.cb_camera.setEnabled(False)
            cam_ok = False
        else:
            self.cb_camera.addItems(self._camera_names)
            if modules.globals.camera_name in self._camera_names:
                self.cb_camera.setCurrentIndex(self._camera_names.index(modules.globals.camera_name))
            cam_ok = True
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        self.cb_camera.currentTextChanged.connect(
            lambda name: (setattr(modules.globals, "camera_name", name), save_switch_states()))
        camera_row.addWidget(self.cb_camera, 1)
        steps.addLayout(camera_row)

        self.btn_live = QPushButton("3. " + _label("Start webcam", "Live"))
        self.btn_live.setObjectName("primary")
        self.btn_live.setEnabled(cam_ok)
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live)
        steps.addWidget(self.btn_live)
        steps.addWidget(_help(_("Close the preview window to stop.")))

        self.sw_virtual_camera = self._switch(
            "virtual_camera", _label("Show it in Zoom, Meet, Teams", "Virtual camera"),
            "Other apps can then pick the camera called OBS Virtual Camera and get "
            "the swapped video (OBS must be installed, and not using that camera itself).")
        steps.addWidget(self.sw_virtual_camera)
        steps.addStretch(1)
        row.addLayout(steps, 1)
        return card

    def _switch(self, field: str, label: str, tip: str) -> _Switch:
        """A switch for one on/off setting in modules.globals, saved when flipped."""
        sw = _Switch(label, getattr(modules.globals, field), _(tip))
        sw.toggled.connect(
            lambda v, f=field: (
                setattr(modules.globals, f, v),
                save_switch_states(),
                self._hardware_label.setText(hardware_line()),
            )
        )
        return sw

    # ── more options: the webcam picture ─────────────────────────────────

    def _card_note(self, text: str) -> QLabel:
        """The line on top of a card saying what of it a cloud model does not use (see _show_cloud)."""
        note = _help(_(text))
        self._card_notes.append(note)
        return note

    def _build_picture_card(self) -> QGroupBox:
        card = QGroupBox(_("Face and picture"))
        grid = QGridLayout(card)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        grid.addWidget(self._card_note(
            "With a cloud model, which replaces the whole person, the webcam uses only Mirror the picture "
            "and Picture size from here. The others, except Smooth mode and Show speed, still apply to "
            "'Swap a face in a photo or video file'."),
            0, 0, 1, 2)

        self.sw_occlusion = self._switch(
            "occlusion_mask", _label("Keep hands and objects in front of the face", "Occlusion Mask"),
            "Your hand, a cup or a microphone stays visible when it passes in front of "
            "your face. Leave on.")
        self.sw_many_faces = self._switch(
            "many_faces", _label("Swap everyone in the picture", "Many faces"),
            "On: every face the camera sees gets the new face. Off: only one face.")
        # Map faces is special — closes mapper when toggled off.
        self.sw_map_faces = _Switch(
            _label("A different face for each person", "Map faces"), modules.globals.map_faces,
            _("You then choose a face photo for each person in the picture. Slower. Leave off for one person."))
        self.sw_map_faces.toggled.connect(self._on_map_faces_toggled)
        self.sw_mirror = self._switch(
            "live_mirror", _("Mirror the picture"),
            "Flips the picture left to right, as in a mirror.")
        self.sw_show_fps = self._switch(
            "show_fps", _label("Show speed", "Show FPS"),
            "Shows how many pictures a second are made, on the preview only. Handy when reporting a problem.")
        self.sw_poisson = self._switch(
            "poisson_blend", _label("Softer face edge (slower)", "Poisson Blend"),
            "Blends the edge of the new face into the skin. Leave off unless you see an edge.")
        switches = [self.sw_occlusion, self.sw_many_faces, self.sw_map_faces,
                    self.sw_mirror, self.sw_show_fps, self.sw_poisson]
        for row, sw in enumerate(switches, 1):
            grid.addWidget(sw, row, 0, 1, 2)
        row = len(switches) + 1

        def menu(label: str, box: QComboBox, tip: str) -> None:
            nonlocal row
            box.setAccessibleName(label)
            box.setAccessibleDescription(_(tip))
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(box, row, 1)
            grid.addWidget(_help(_(tip)), row + 1, 1)
            row += 2

        # Smooth mode: globals.live_async_swap is "auto", True or False.
        self.cb_smooth = _Menu()
        self.cb_smooth.addItems([_("Automatic"), _("Always on"), _("Off")])
        self.cb_smooth.setCurrentIndex(_SMOOTH_CHOICES.index(modules.globals.live_async_swap))
        self.cb_smooth.currentIndexChanged.connect(
            lambda i: (setattr(modules.globals, "live_async_swap", _SMOOTH_CHOICES[i]), save_switch_states(),
                       self._hardware_label.setText(hardware_line())))
        menu(_label("Smooth mode", "Async swap"), self.cb_smooth,
             "For a slow computer: the picture stays smooth while the mouth and eyes follow a "
             "moment behind. Automatic turns it on only where the swap is too slow without it. "
             "Used with one face, not with the two switches for several people.")

        self.cb_resolution = _Menu()
        # 1280 x 720 is what video calls show. Higher tiers are useful when the
        # camera supports them natively (DSLR + capture card, USB 3.0 webcams).
        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)
        cur = tuple(modules.globals.capture_resolution)
        idx = next((i for i, (_, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        self.cb_resolution.setCurrentIndex(idx)
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        menu(_label("Picture size", "Resolution:"), self.cb_resolution,
             "Asked from the camera at the next start; it gives the nearest size it has. "
             "1280 x 720 looks best in video calls. Pick 640 x 480 if the video stutters.")

        self.cb_enhancer = _Menu()
        self.cb_enhancer.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256"])
        initial = "None"
        if modules.globals.fp_ui.get("face_enhancer", False):
            initial = "GFPGAN"
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            initial = "GPEN-512"
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            initial = "GPEN-256"
        self.cb_enhancer.setCurrentText(initial)
        self.cb_enhancer.currentTextChanged.connect(self._on_enhancer_change)
        menu(_label("Extra face detail", "Face Enhancer:"), self.cb_enhancer,
             "Redraws the face with more detail, which makes live video much slower. "
             "Leave on None for the webcam; it suits photos and video files.")

        self.cb_det_size = _Menu()
        self._det_size_options = [160, 320, 640]
        for v in self._det_size_options:
            self.cb_det_size.addItem(f"{v} x {v}")
        cur_det = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
        # Normalize to a valid option first so .index() can never raise: fall back
        # to the default size, then to the last (highest) option if even that is
        # somehow missing.
        if cur_det not in self._det_size_options:
            cur_det = (modules.globals.DEFAULT_DET_SIZE
                       if modules.globals.DEFAULT_DET_SIZE in self._det_size_options
                       else self._det_size_options[-1])
        self.cb_det_size.setCurrentIndex(self._det_size_options.index(cur_det))
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        menu(_label("Face search size", "Det size:"), self.cb_det_size,
             "Leave on 640: it finds the face most reliably. Smaller is a little faster "
             "but loses faces further from the camera.")
        return card

    # ── more options: the model, on this computer or in the cloud ────────

    def _build_model_card(self) -> QGroupBox:
        from modules import cloud
        from modules.processors.frame.face_swapper import SWAP_MODEL_CHOICES
        card = QGroupBox(_("Model"))
        column = QVBoxLayout(card)
        column.setSpacing(6)

        row = QHBoxLayout()
        row.addWidget(QLabel(_("Where the swap is made")))
        self._cloud_choices = ["", *cloud.MODELS]
        self.cb_cloud = _Menu()
        self.cb_cloud.setAccessibleName(_("Where the swap is made"))
        self.cb_cloud.addItem(_("On this computer (private, no charge per minute)"))
        for name, model in cloud.MODELS.items():
            self.cb_cloud.addItem(f"{model['name']}: in the cloud, about ${cloud.per_minute(name):.2f} a minute")
        # May be narrower than its longest entry: that one alone made the page wider than the window.
        self.cb_cloud.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_cloud.setMinimumContentsLength(20)
        self.cb_cloud.setCurrentIndex(self._cloud_choices.index(modules.globals.cloud_model))
        self.cb_cloud.currentIndexChanged.connect(self._on_cloud_change)
        row.addWidget(self.cb_cloud, 1)
        column.addLayout(row)
        self._cloud_info = _help("")
        column.addWidget(self._cloud_info)

        # Shown while the swap is made on this computer: the model that draws the face.
        self._local_details = QWidget()
        local = QVBoxLayout(self._local_details)
        local.setContentsMargins(0, 0, 0, 0)
        local.setSpacing(4)
        face_row = QHBoxLayout()
        label = _label("Face model", "Swap model:")
        face_row.addWidget(QLabel(label))
        self.cb_swap_model = _Menu()
        self.cb_swap_model.addItems(["Auto" if name == "auto" else name for name in SWAP_MODEL_CHOICES])
        self.cb_swap_model.setCurrentIndex(SWAP_MODEL_CHOICES.index(modules.globals.swap_model))
        self.cb_swap_model.currentIndexChanged.connect(
            lambda i: self._on_swap_model_change(SWAP_MODEL_CHOICES[i]))
        self.cb_swap_model.setToolTip(_(
            "Auto and inswapper_128: the original model, drawn at 256 px on close faces where "
            "the hardware is fast enough. hyperswap_1a_256 / 1b: 256 px, a different look. "
            "alphaface_256: most natural close-ups, about 6x slower."))
        tip = _("Auto is inswapper_128, the original and the default. hyperswap_1a_256 and hyperswap_1b_256 "
                "give a different look, drawn at 256 px. alphaface_256 gives the most natural close-ups but "
                "is about 6 times slower. Those three need a download of about 500 MB the first time. "
                "A new choice is used at once, also while the webcam is on, after a pause of a few seconds.")
        self.cb_swap_model.setAccessibleName(label)
        self.cb_swap_model.setAccessibleDescription(tip)
        face_row.addWidget(self.cb_swap_model, 1)
        local.addLayout(face_row)
        local.addWidget(_help(tip))
        column.addWidget(self._local_details)

        # Shown once a cloud model is chosen: the key, and the limit on what a start can cost.
        self._cloud_details = QWidget()
        details = QVBoxLayout(self._cloud_details)
        details.setContentsMargins(0, 0, 0, 0)
        details.setSpacing(6)
        key_row = QHBoxLayout()
        self.ed_cloud_key = QLineEdit()
        self.ed_cloud_key.setEchoMode(QLineEdit.EchoMode.Password)  # never readable on a shared screen
        self.ed_cloud_key.setPlaceholderText(_("Paste your Reactor API key here (it starts with rk_)"))
        self.ed_cloud_key.setAccessibleName(_("Reactor API key"))
        self.btn_cloud_get = QPushButton(_("Get a key"))
        self.btn_cloud_get.setObjectName("secondary")
        self.btn_cloud_get.setToolTip(_("Opens reactor.inc in your browser: create an account or sign in, "
                                        "click your user icon, open API Keys, create a key."))
        self.btn_cloud_get.clicked.connect(lambda: webbrowser.open(cloud.KEYS_PAGE))
        self.btn_cloud_key = QPushButton(_("Check and save"))
        self.btn_cloud_key.setObjectName("secondary")
        self.btn_cloud_key.clicked.connect(self._on_cloud_key)
        self.btn_cloud_forget = QPushButton(_("Forget"))
        self.btn_cloud_forget.setObjectName("secondary")
        self.btn_cloud_forget.setToolTip(_("Removes the saved key from this computer."))
        self.btn_cloud_forget.clicked.connect(self._on_cloud_forget)
        details.addWidget(self.ed_cloud_key)  # a row of its own: with the buttons it is wider than the window
        key_row.addWidget(self.btn_cloud_get)
        key_row.addWidget(self.btn_cloud_key)
        key_row.addWidget(self.btn_cloud_forget)
        details.addLayout(key_row)
        self._cloud_key_label = _help("")
        details.addWidget(self._cloud_key_label)

        limit_row = QHBoxLayout()
        limit_row.addWidget(QLabel(_("Stop by itself after")))
        self.cb_cloud_minutes = _Menu()
        self.cb_cloud_minutes.setAccessibleName(_("Stop by itself after"))
        self.cb_cloud_minutes.addItems([f"{minutes} minutes" for minutes in cloud.MINUTES])
        self.cb_cloud_minutes.setCurrentIndex(cloud.MINUTES.index(modules.globals.cloud_minutes))
        self.cb_cloud_minutes.currentIndexChanged.connect(
            lambda i: (setattr(modules.globals, "cloud_minutes", cloud.MINUTES[i]), save_switch_states(),
                       self._show_cloud()))
        limit_row.addWidget(self.cb_cloud_minutes, 1)
        details.addLayout(limit_row)
        self._cloud_limit_label = _help("")
        details.addWidget(self._cloud_limit_label)
        column.addWidget(self._cloud_details)
        return card

    def _show_cloud(self, key_note: str = "") -> None:
        """The Model card, the other cards and the Start button, as they read for the model now chosen."""
        from modules import cloud
        model = modules.globals.cloud_model
        self._cloud_details.setVisible(bool(model))
        self._local_details.setVisible(not model)
        # Read only by the live swap on this computer (_ProcessingWorker), neither by a cloud session
        # (_CloudWorker) nor by a file swap. The rest of those cards still apply to a file: the notes say so.
        # A webcam on this computer that is still on uses them until it is stopped (see the preview's closeEvent).
        preview = _WEBCAM_PREVIEW
        local_live = preview is not None and preview.isVisible() and not preview.cloud_model
        for widget in (self.cb_smooth, self.sw_show_fps):
            widget.setEnabled(not model or local_live)
        for note in self._card_notes:
            note.setVisible(bool(model))
        if hasattr(self, "_hardware_label"):
            self._hardware_label.setText(hardware_line())
        if not model:
            self.btn_live.setText("3. " + _label("Start webcam", "Live"))
            self._cloud_info.setText(_(
                "The face is swapped on this computer: private, no charge per minute, the face only. The cloud "
                "models in this menu replace the whole person instead, on rented hardware, for money."))
            return
        a_minute = cloud.per_minute(model)
        # On a line of its own: beside the label it made the whole page wider than the window.
        self.btn_live.setText(f"3. Start webcam\n(${a_minute:.2f} a minute)")
        self._cloud_info.setText(
            "What it does: replaces the whole person in the picture (face, hair, body and usually "
            "the clothes) with the person in your face photo, the way Decart's Lucy does. The swap "
            "on this computer changes the face only.\n"
            f"Cost: about ${a_minute:.2f} a minute (${a_minute * 60:.2f} an hour), paid by you to Reactor "
            "(reactor.inc) from your own account. You pay from the moment Reactor has a machine ready "
            "for you, a few seconds before the first picture, until the preview window is closed, also "
            "while nothing moves. Waiting for a machine is free.\n"
            "Limits: your camera video and the first face photo are sent to Reactor while it is on. "
            f"Expect a delay and a smaller picture. {cloud.MODELS[model]['note']} No sound is sent. "
            "Reactor checks photos and ends a session that breaks its rules, which forbid copying a "
            "real person without their consent. The mask, the sliders, Smooth mode and the switches "
            "for several people do not apply. A photo or video file is still swapped on this computer, "
            "with the face model chosen under 'On this computer'. "
            "We have not yet run it with a real account ourselves.")
        most = a_minute * modules.globals.cloud_minutes
        self._cloud_limit_label.setText(
            f"A webcam left on cannot run up a bill: one start costs about ${most:.2f} at most. "
            "Reactor is told the same limit and ends the session itself.")
        source = cloud.key_source() if cloud.installed() else ""
        if not cloud.installed():
            python = "venv\\Scripts\\python" if sys.platform == "win32" else "venv/bin/python"
            key_note = ("One more install is needed first. In the app's folder run: "
                        f"{python} -m pip install -r requirements-cloud.txt (see the README), "
                        "then start the app again.")
        elif source == "environment":
            key_note = (f"The key comes from {cloud.KEY_ENV}, set before the app was started. "
                        "Remove that setting to use a key saved here.")
        elif not key_note:
            key_note = {
                "keychain": "A key is saved in this computer's keychain, never in the app's folder.",
                "this run": "A key is in use until you close the app: this computer has no keychain "
                            "to keep it in.",
            }.get(source, "No key yet. 'Get a key' opens Reactor: create an account or sign in, click "
                          "your user icon, open API Keys, create a key and paste it here. Reactor "
                          "says a new account starts with a small free balance.")
        self._cloud_key_label.setText(key_note)
        for widget in (self.ed_cloud_key, self.btn_cloud_key, self.btn_cloud_forget):
            widget.setEnabled(cloud.installed() and source != "environment")

    def _on_cloud_change(self, index: int) -> None:
        modules.globals.cloud_model = self._cloud_choices[index]
        if modules.globals.cloud_model:
            close_mapper_window()  # its own start button would start a cloud session unchecked
        save_switch_states()
        self._show_cloud()
        if not _end_cloud_session_not_chosen() and _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
            update_status("Used from the next start: close the preview window, then click Start webcam.")

    def _on_cloud_key(self) -> None:
        """Asks Reactor whether it takes the key (free), then keeps it."""
        from modules import cloud
        value, model = self.ed_cloud_key.text().strip(), modules.globals.cloud_model
        if not value or not model:
            self._show_cloud("Paste the key into the box first.")
            return
        self._show_cloud("Asking Reactor whether it accepts the key...")
        self.btn_cloud_key.setEnabled(False)  # after the line above, which switches it on; the answer does again

        def checked(problem) -> None:
            if problem is None:  # the check itself failed: update_status said why
                problem = "The key could not be checked."
            if problem:
                self._show_cloud(problem)
                return
            kept = cloud.keep_key(value)
            self.ed_cloud_key.clear()
            self._show_cloud("Reactor accepts the key. It is saved in this computer's keychain." if kept
                             else "Reactor accepts the key. This computer has no keychain to save it "
                                  "in, so it lasts until you close the app.")

        _in_background(lambda: cloud.check_key(value, model), checked)

    def _on_cloud_forget(self) -> None:
        from modules import cloud
        cloud.keep_key("")
        self.ed_cloud_key.clear()
        self._show_cloud(
            "The key could not be removed from this computer's keychain. Remove the entry 'faceswapper' "
            "in Keychain Access (Mac) or Credential Manager (Windows)."
            if cloud.key_source() == "keychain" else "")

    def _cloud_not_ready(self) -> str:
        """What is still missing before a cloud session can start; "" when nothing is."""
        from modules import cloud
        source = modules.globals.source_path
        if not cloud.installed():
            return "The cloud model needs one more install: see 'Model' under More options."
        if not source or not is_image(source):
            return "Choose a face photo first (step 1)."
        if not cloud.key():
            return "Enter your Reactor key first: More options, Model."
        return ""

    # ── more options: fine tuning ────────────────────────────────────────

    def _build_sliders_card(self) -> QGroupBox:
        card = QGroupBox(_("Fine tuning (back to these values at every start)"))
        grid = QGridLayout(card)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)

        def slider(row, label, tip, min_v, max_v, value, denom, on_change):
            s = _Slider(Qt.Orientation.Horizontal)
            s.setAccessibleName(label)
            s.setAccessibleDescription(_(tip))
            s.setRange(int(min_v * denom), int(max_v * denom))
            s.setValue(int(value * denom))
            s.valueChanged.connect(lambda iv: on_change(iv / denom))
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(s, row, 1)
            grid.addWidget(_help(_(tip)), row + 1, 1)
            return s

        grid.addWidget(self._card_note(
            "Not used for the webcam with a cloud model, which replaces the whole person. "
            "They still apply to 'Swap a face in a photo or video file'."), 0, 0, 1, 2)
        self.s_transparency = slider(
            1, _label("Swap strength", "Transparency"),
            "All the way right shows the new face completely; lower lets your own face show through.",
            0.0, 1.0, modules.globals.opacity, 100, self._on_transparency_change)
        self.s_sharpness = slider(
            3, _label("Extra sharpening", "Sharpness"),
            "Makes the face area crisper. Too much looks grainy. All the way left is off.",
            0.0, 5.0, modules.globals.sharpness, 10, self._on_sharpness_change)
        # Mouth mask — always starts at 0 (disabled) on launch
        self.s_mouth = slider(
            5, _label("Show my real mouth", "Mouth Mask"),
            "All the way left keeps the new face's mouth; further right shows more of your own mouth and chin.",
            0.0, 100.0, modules.globals.mouth_mask_size, 1, self._on_mouth_mask_change)
        self.s_mouth.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.sliderReleased.connect(self._on_mouth_mask_released)
        return card

    # ── more options: a photo or video file instead of the webcam ────────

    def _build_file_card(self) -> QGroupBox:
        card = QGroupBox(_("Swap a face in a photo or video file"))
        row = QHBoxLayout(card)
        row.setSpacing(20)

        self.target_label = _make_image_drop(_("Photo or video"), (200, 200))
        thumb = _thumbnail(modules.globals.target_path)
        if thumb:
            self.target_label.setPixmap(thumb)
        row.addWidget(self.target_label, alignment=Qt.AlignmentFlag.AlignTop)

        column = QVBoxLayout()
        column.setSpacing(6)
        self.btn_select_target = QPushButton(_label("Choose photo or video", "Select a target"))
        self.btn_select_target.setToolTip(
            _("Choose the target image or video to apply face swap to")
        )
        self.btn_select_target.clicked.connect(self._on_select_target)
        column.addWidget(self.btn_select_target)

        buttons = QHBoxLayout()
        self.btn_start = QPushButton(_label("Save the swapped file", "Start"))
        self.btn_start.setToolTip(_("Begin processing the target image/video with selected face"))
        self.btn_start.clicked.connect(self._on_start)
        self.btn_start.setEnabled(not getattr(self, "_switching", 0))  # rebuilt while a model loads
        self.btn_preview = QPushButton(_("Preview"))
        self.btn_preview.setObjectName("secondary")
        self.btn_preview.setToolTip(_("Show/hide a preview of the processed output"))
        self.btn_preview.clicked.connect(self._on_toggle_preview)
        buttons.addWidget(self.btn_start)
        buttons.addWidget(self.btn_preview)
        column.addLayout(buttons)
        column.addWidget(_help(_(
            "Uses the face photo chosen at the top. This is not the webcam: it makes a new file.")))

        extras = QHBoxLayout()
        self.btn_swap = QPushButton(_("Swap the two photos"))
        self.btn_swap.setObjectName("secondary")
        self.btn_swap.setToolTip(_("Swap source and target images"))
        self.btn_swap.clicked.connect(self._on_swap_paths)
        self.btn_random_face = QPushButton(_("Try a random face"))
        self.btn_random_face.setObjectName("secondary")
        self.btn_random_face.setToolTip(
            _("Get a random face from thispersondoesnotexist.com")
        )
        self.btn_random_face.clicked.connect(self._on_random_face)
        extras.addWidget(self.btn_swap)
        extras.addWidget(self.btn_random_face)
        column.addLayout(extras)

        self.sw_keep_fps = self._switch("keep_fps", _label("Keep the video's speed", "Keep fps"),
                                        "The new video keeps the frame rate of the original.")
        self.sw_keep_audio = self._switch("keep_audio", _label("Keep the sound", "Keep audio"),
                                          "The new video keeps the sound of the original.")
        self.sw_keep_frames = self._switch("keep_frames", _label("Keep the working files", "Keep frames"),
                                           "Leaves the temporary pictures on disk afterwards. Only for finding a fault.")
        for sw in (self.sw_keep_fps, self.sw_keep_audio, self.sw_keep_frames):
            column.addWidget(sw)
        row.addLayout(column, 1)
        return card

    def _on_reset(self) -> None:
        """Every option back to what this app ships with. The face photo, the
        camera and the virtual camera switch are a set-up, not options: kept."""
        was_model, was_det = modules.globals.swap_model, modules.globals.det_size
        if modules.globals.map_faces:
            close_mapper_window()  # as when its switch is turned off
        for key, value in _DEFAULTS.items():
            if key not in _SET_UP:
                setattr(modules.globals, key, copy.deepcopy(value))
        modules.globals.opacity, modules.globals.sharpness = 1.0, 0.0
        modules.globals.face_swapper_enabled = True
        modules.globals.mouth_mask_size, modules.globals.mouth_mask = 0.0, False
        save_switch_states()
        self._build()
        if modules.globals.det_size != was_det:
            reset_face_analyser()
        if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
            get_frame_processors_modules(modules.globals.frame_processors)  # the enhancer is off again
        if modules.globals.swap_model != was_model:
            self._on_swap_model_change(modules.globals.swap_model)
        else:
            update_status("Back to the recommended settings.")
        _end_cloud_session_not_chosen()

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label_text, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            save_switch_states()
            # Pre-translate the static template; append the dynamic size after
            # so the message still participates in localization (update_status
            # only translates whole-string keys).
            update_status(
                _("Picture size, used from the next webcam start:")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    # ── slot handlers ────────────────────────────────────────────────────

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def _on_select_source(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        # Several photos of one person (front, turned left and right) may be
        # picked at once: their faces are averaged (face_analyser.get_source_face).
        paths, _filter = QFileDialog.getOpenFileNames(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        self.choose_source(paths)

    def choose_source(self, paths: List[str]) -> None:
        """The face photo(s) to wear; what '1. Choose face photo' does with its dialog's answer."""
        global _RECENT_SOURCE_DIR
        images = [p for p in paths if is_image(p)]
        if images:
            path = images[0]
            thumb = _thumbnail(path)
            if thumb is None:  # e.g. a download that was cut off: the photo chosen before stays
                _emit_status(_("That photo could not be opened. Choose another one."))
                return
            modules.globals.source_path = path
            modules.globals.source_paths = images
            _RECENT_SOURCE_DIR = os.path.dirname(path)
            self.source_label.setPixmap(thumb)
            self.source_label.setText("")
            save_switch_states()  # remembered for the next start
            if len(images) > 1:
                _emit_status(_("{n} source photos: their faces are averaged into one.").format(n=len(images)))
            if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible() and _WEBCAM_PREVIEW.cloud_model:
                # The cloud model got its photo when it started.
                update_status("Used from the next start: close the preview window, then click Start webcam.")
        elif not paths:
            return
        else:
            modules.globals.source_path = None
            self.source_label.clear()
            self.source_label.setText(_("Face photo"))

    def _on_select_target(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an target image or video"),
            _RECENT_TARGET_DIR or "",
            _MEDIA_FILE_FILTER,
        )
        self.choose_target(path)

    def choose_target(self, path: str) -> None:
        """The photo or video to swap a face in; what 'Choose photo or video' does with its dialog's answer."""
        global _RECENT_TARGET_DIR
        if not path:
            return
        if is_image(path) or is_video(path):
            thumb = _thumbnail(path)
            if thumb is None and is_image(path):
                _emit_status(_("That photo could not be opened. Choose another one."))
                return
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            if thumb:
                self.target_label.setPixmap(thumb)
                self.target_label.setText("")
        else:
            modules.globals.target_path = None
            self.target_label.clear()
            self.target_label.setText(_("Photo or video"))

    def _on_random_face(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            # Download into a staging file and validate there. Writing straight
            # to temp_path would destroy the image currently in use whenever a
            # later fetch comes back bad, and content-type alone does not prove
            # the bytes decode.
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = render_image_preview(staging_path, (200, 200))
                if imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            modules.globals.source_path = temp_path
            self.source_label.setPixmap(pixmap)
            self.source_label.setText("")
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")

    def _on_swap_paths(self) -> None:
        global _RECENT_SOURCE_DIR, _RECENT_TARGET_DIR
        sp = modules.globals.source_path
        tp = modules.globals.target_path
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        modules.globals.source_path, modules.globals.target_path = tp, sp
        _RECENT_SOURCE_DIR = os.path.dirname(tp)
        _RECENT_TARGET_DIR = os.path.dirname(sp)
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self.source_label.setPixmap(render_image_preview(tp, (200, 200)))
        self.target_label.setPixmap(render_image_preview(sp, (200, 200)))
        self.source_label.setText("")
        self.target_label.setText("")

    def _on_map_faces_toggled(self, value: bool) -> None:
        modules.globals.map_faces = value
        save_switch_states()
        self._hardware_label.setText(hardware_line())
        if not value:
            close_mapper_window()

    def _on_enhancer_change(self, choice: str) -> None:
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            _update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            _update_tumbler(selected, True)
        save_switch_states()

    def _on_swap_model_change(self, name: str) -> None:
        from modules.processors.frame.face_swapper import SWAPPER_256, SWAPPER_AUTO, _wanted_model, switch_face_swapper
        modules.globals.swap_model = name
        save_switch_states()
        download = " (a first use downloads 400 to 560 MB)" if (_wanted_model() or SWAPPER_AUTO) in SWAPPER_256 else ""
        update_status(f"Face model: {name}. Loading it{download}; "
                      "the current one keeps running until then...")
        # No Start until it is in place: a render would change model partway.
        self._switching = getattr(self, "_switching", 0) + 1
        self.btn_start.setEnabled(False)

        def switched(_result) -> None:
            self._hardware_label.setText(hardware_line())
            self._switching -= 1
            if not self._switching:
                self.btn_start.setEnabled(True)

        _in_background(switch_face_swapper, switched)

    def _on_transparency_change(self, value: float) -> None:
        modules.globals.opacity = value
        pct = int(value * 100)
        if pct == 0:
            modules.globals.fp_ui["face_enhancer"] = False
            update_status("Swap strength 0%: the face is not swapped.")
        else:
            modules.globals.face_swapper_enabled = True
            update_status(f"Swap strength {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        update_status(f"Extra sharpening {value:.1f}")

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False

    def _on_start(self) -> None:
        if _refused():
            return
        if _MAPPER is not None and _MAPPER.isVisible():
            update_status("Please complete pop-up or close it.")
            return
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            find = lambda: None  # noqa: E731
            if is_image(modules.globals.target_path):
                find = get_unique_faces_from_target_image
            elif is_video(modules.globals.target_path):
                find = get_unique_faces_from_target_video
            update_status("Getting unique faces")

            def found(result) -> None:
                self._set_busy(False)
                if result is None:
                    return  # it failed, and said why
                if modules.globals.source_target_map:
                    _open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
                else:
                    update_status("No faces found in target")

            self._set_busy(True)
            _in_background(lambda: find() or True, found)
        else:
            self._select_output_and_start()

    def _set_busy(self, busy: bool) -> None:
        """While a job runs in the background, nothing that changes what it reads."""
        widgets = (self.btn_start, self.btn_select_source, self.btn_select_target,
                   self.btn_swap, self.btn_live, self.sw_map_faces, self.cb_swap_model,
                   self.btn_reset)  # a reset rebuilds these widgets, enabled
        if busy:
            self._enabled_before = {w: w.isEnabled() for w in widgets}
        for w in widgets:
            w.setEnabled(not busy and getattr(self, "_enabled_before", {}).get(w, True))

    def _select_output_and_start(self) -> None:
        if is_image(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save image output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.png"),
                _IMAGE_FILE_FILTER,
            )
        elif is_video(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self, _("save video output file"),
                os.path.join(_RECENT_OUTPUT_DIR or "", "output.mp4"),
                _VIDEO_FILE_FILTER,
            )
        else:
            return
        self.save_to(path)

    def save_to(self, path: str) -> None:
        """Swaps the chosen file into ``path``, in the background."""
        global _RECENT_OUTPUT_DIR
        if path and not _refused():
            modules.globals.output_path = path
            _RECENT_OUTPUT_DIR = os.path.dirname(path)
            self._set_busy(True)
            _in_background(self._start_cb, lambda _result: self._set_busy(False))

    def _on_toggle_preview(self) -> None:
        if _PREVIEW is None:
            return
        if _PREVIEW.isVisible():
            _PREVIEW.hide()
        elif modules.globals.source_path and modules.globals.target_path:
            _PREVIEW.init_for_target()
            _PREVIEW.refresh_frame(0)
            _PREVIEW.show()

    def _on_live(self) -> None:
        if _refused():
            return
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No camera available")
            return
        camera_index = self._camera_indices[idx]
        if (_WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible()
                and _WEBCAM_PREVIEW.camera_index == camera_index
                and _WEBCAM_PREVIEW.resolution == tuple(modules.globals.capture_resolution)
                and _WEBCAM_PREVIEW.cloud_model == modules.globals.cloud_model
                and (modules.globals.cloud_model or not modules.globals.map_faces)):
            # Already live on this camera as asked (or a second click arrived
            # while it was starting): show it rather than restart it.
            _WEBCAM_PREVIEW.raise_()
            _WEBCAM_PREVIEW.activateWindow()
            return
        if modules.globals.cloud_model:  # the swap is made at Reactor: no model of this computer is needed
            problem = self._cloud_not_ready()
            if problem:
                update_status(problem)
                return
            save_switch_states()
            _open_webcam_preview(camera_index)
            return
        if _LIVE_MAPPER is not None and _LIVE_MAPPER.isVisible():
            update_status("Source x Target Mapper is already open.")
            _LIVE_MAPPER.raise_()
            return
        if not modules.globals.map_faces:
            if modules.globals.source_path is None:
                update_status("Choose a face photo first (step 1).")
                return
            from modules import face_analyser
            from modules.processors.frame import face_swapper
            if face_analyser.FACE_ANALYSER is None or face_swapper.FACE_SWAPPER is None:
                update_status("Loading models, the first time takes up to a minute...")
            try:
                face_analyser.get_face_analyser()
                if face_swapper.get_face_swapper() is None:
                    return  # it said why
                if modules.globals.occlusion_mask:
                    face_swapper.get_occluders()
            except Exception as error:
                update_status(f"The webcam could not start: {error}")
                return
            # What runs, and on which hardware: the line to send when asking for
            # help. It has its own place: the status line is overwritten at once
            # (by "Virtual camera on", for one).
            face_swapper.keep_live_choices()  # made now, not at Live's first frames: saved below
            self._hardware_label.setText(hardware_line())
            save_switch_states()  # with what was chosen for this machine (globals.tuned)
            update_status("The webcam is on. Close the preview window to stop.")
            _open_webcam_preview(camera_index)
        else:
            modules.globals.source_target_map = []
            _open_live_mapper_dialog(camera_index, modules.globals.source_target_map)

    def open_licence(self, auto: bool = False) -> None:
        """The code dialog: by "Enter a code", or by itself (auto) while nothing may be started. One that came up
        by itself goes by itself once something may be started again (_licence_tick), and shows nothing from an
        earlier opening: neither the code typed then nor what its check said."""
        if modules.globals.engine:
            return
        if self._licence_dialog is None:
            self._licence_dialog = LicenceDialog(self)
        self._licence_auto = auto
        if auto:
            self._licence_dialog.forget()
        self._licence_dialog.refresh()
        self._licence_dialog.show()
        self._licence_dialog.raise_()
        self._licence_dialog.activateWindow()
        self._licence_dialog.field.setFocus()

    def _licence_tick(self) -> None:
        """Twice a second: the trial's time in the title, and the code dialog up while nothing may be started."""
        state = licence.status()
        trial = state["state"] == "trial"
        self.setWindowTitle(f"{self._title} - {_(state['message'])}" if trial else self._title)
        self.btn_code.setVisible(state["state"] != "licensed")
        dialog = self._licence_dialog
        shown = dialog is not None and dialog.isVisible()
        if state["state"] in LicenceDialog.LOCKED and not shown:
            self.open_licence(auto=True)
        elif shown and state["state"] == "licensed":
            dialog.field.clear()
            dialog.accept()  # closes by itself: everything works again
            update_status(state["note"] or state["message"])
        elif shown and self._licence_auto and state["state"] not in LicenceDialog.LOCKED:
            dialog.accept()  # came up by itself, goes by itself: the trial is back ("Try again" worked)
            update_status(state["message"])
        elif shown:
            dialog.refresh()

    def closeEvent(self, event):
        save_switch_states()  # whatever Live chose for this machine after the last save
        self._destroy_cb()
        event.accept()


class LicenceDialog(QDialog):
    """Asks for the code bought from the owner; modules.licence decides, this only shows what it says and hands
    it the code. Up by itself while the trial is over or its server cannot be reached, and then it cannot be
    closed: no close button, Escape and the window's X do nothing, and every window behind it is blocked. Opened
    by "Enter a code" during the trial, it can be. Never in the engine (MainWindow.open_licence)."""

    LOCKED = ("over", "offline")

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(_("Enter a code"))
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        for hint in (Qt.WindowType.CustomizeWindowHint, Qt.WindowType.WindowTitleHint,
                     Qt.WindowType.WindowCloseButtonHint):
            self.setWindowFlag(hint, True)  # the close button is taken off while nothing may be started (refresh)
        self._closable = True
        self._quitting = False  # the system's Quit is on its way (eventFilter): reject() then lets it through
        self._said = ""  # a note of the dialog's own ("Type or paste the code first."), until the next Unlock
        self._old = None  # the licence's note from an earlier opening, not shown again (forget)
        layout = QVBoxLayout(self)
        self._message = QLabel()
        self._message.setWordWrap(True)
        layout.addWidget(self._message)
        label = QLabel(_("Code"))
        self.field = QLineEdit()
        self.field.setMaxLength(64)
        self.field.setPlaceholderText("XXXXX-XXXXX-XXXXX-XXXXX")
        self.field.setAccessibleName(_("Code"))
        self.field.setInputMethodHints(Qt.InputMethodHint.ImhNoPredictiveText | Qt.InputMethodHint.ImhNoAutoUppercase)
        label.setBuddy(self.field)
        layout.addWidget(label)
        layout.addWidget(self.field)
        self._note = QLabel()
        self._note.setWordWrap(True)
        self._note.setAccessibleName(_("What the last check said"))
        layout.addWidget(self._note)
        row = QHBoxLayout()
        self.btn_unlock = QPushButton(_("Unlock"))
        self.btn_unlock.setDefault(True)  # Enter in the field
        self.btn_unlock.clicked.connect(self._unlock)
        row.addWidget(self.btn_unlock)
        for name, text, act in (("btn_buy", "Get a code", lambda: webbrowser.open(licence.status()["buy"])),
                                ("btn_help", "Help", lambda: webbrowser.open(licence.status()["help"])),
                                ("btn_retry", "Try again", licence.retry),
                                ("btn_quit", "Quit", lambda: self.parentWidget().close())):  # as the window's own quit
            button = QPushButton(_(text))
            button.setObjectName("secondary")
            button.setAutoDefault(False)
            button.clicked.connect(act)
            setattr(self, name, button)
            row.addWidget(button)
        layout.addLayout(row)
        self.refresh()

    def _locked(self) -> bool:
        return licence.status()["state"] in self.LOCKED

    def _unlock(self) -> None:
        code = self.field.text()
        if not code.strip():  # as the page: nothing is sent
            self._said = "Type or paste the code first."
            self._note.setText(_(self._said))
            return
        self._said, self._old = "", None
        licence.enter(code)

    def forget(self) -> None:
        """Opened by itself: an earlier opening's code and the note its check left are not shown again."""
        self.field.clear()
        self._said, self._old = "", licence.status()["note"]

    def refresh(self) -> None:
        state = licence.status()
        closable = state["state"] not in self.LOCKED
        if closable != self._closable:
            self._closable = closable
            shown = self.isVisible()
            self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, closable)  # hides the dialog: shown again
            if shown:
                self.show()
        self._message.setText(_(state["message"]))
        self._note.setText(_(self._said or ("" if state["note"] == self._old else state["note"])))
        self.btn_unlock.setEnabled(not state["busy"])
        self.btn_unlock.setText(_("Checking…") if state["busy"] else _("Unlock"))
        self.btn_retry.setVisible(state["state"] == "offline" and state["retry"])  # not where it cannot help
        self.btn_retry.setEnabled(not state["checking"])
        self.btn_retry.setText(_("Checking…") if state["checking"] else _("Try again"))

    # The system's Quit (Cmd+Q, the Dock, logging out) first closes the active modal window, which asks reject():
    # refused while locked, it would call off the whole quit. A filter on the application, only while the dialog
    # is shown (one left on would see every event of the program), notes that a Quit is on its way.
    def showEvent(self, event) -> None:
        self._quitting = False
        QApplication.instance().installEventFilter(self)
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        QApplication.instance().removeEventFilter(self)
        super().hideEvent(event)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Quit:
            self._quitting = True
        return False

    def reject(self) -> None:  # Escape, and the window's X (QDialog.closeEvent asks this)
        if not self._locked() or self._quitting:
            super().reject()


def _update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    # If we're currently in a live preview, refresh frame processors so
    # toggling enhancers takes effect immediately.
    if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
        get_frame_processors_modules(modules.globals.frame_processors)


# ─── preview window (still-image / video scrub) ──────────────────────────


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(_("Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)
        self._licence_poll = False  # a redraw is due once the trial's first seconds are in (refresh_frame)

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def _licence_again(self) -> None:
        self._licence_poll = False
        if self.isVisible():
            self.refresh_frame(self._slider.value())

    def refresh_frame(self, frame_number: int = 0) -> None:
        if not (modules.globals.source_path and modules.globals.target_path):
            return
        # On the window's thread: spend() must not wait here for the run's first seconds (up to about 6 s, a
        # frozen window). It asks; while the answer is on its way the frame is drawn when it comes.
        if not licence.spend(wait=False):  # the trial is used up: no swap is drawn
            state = licence.status()
            if state["checking"]:
                update_status(licence.CHECKING)
                if not self._licence_poll:
                    self._licence_poll = True
                    QTimer.singleShot(250, self._licence_again)
            else:
                update_status(state["message"])
            return
        update_status("Processing...")
        temp_frame = get_video_frame(modules.globals.target_path, frame_number)
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_frame = imread_unicode(modules.globals.source_path)
        if source_frame is None:
            update_status(
                f"Could not read source image: {modules.globals.source_path}"
            )
            return
        source_face = get_source_face(modules.globals.source_path)
        from modules.processors.frame.core import get_frame_processors_modules as _gfpm
        for fp in _gfpm(modules.globals.frame_processors):
            if hasattr(fp, "forget_faces"):
                fp.forget_faces()  # the slider jumps: the frame shown before is not the one before this
            temp_frame = fp.process_frame(source_face, temp_frame)
        # Fit to current widget size while preserving aspect ratio.
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(_bgr_to_qpixmap(temp_frame))
        update_status("Processing succeed!")


# ─── webcam preview window ───────────────────────────────────────────────


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow."""

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event

    def run(self) -> None:
        # perf_counter: time.monotonic() moves in 15.6 ms steps on Windows before
        # Python 3.13, which is half a frame; _carried_on divides two such differences.
        last_frame_at = time.perf_counter()
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret:
                if time.perf_counter() - last_frame_at > CAMERA_SILENCE_S:
                    update_status("The camera stopped sending pictures. Is another app using it? "
                                  "Click '3. Start webcam' to try again.")
                    self._stop.set()
                    break
                time.sleep(0.01)
                continue
            last_frame_at = time.perf_counter()
            shot = (frame, last_frame_at)  # with its camera time: see _carried_on
            try:
                self._queue.put_nowait(shot)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(shot)
                except queue.Full:
                    pass


def _swap_off_loop() -> bool:
    """Whether Live runs the swap model off its loop (AsyncLiveSwapper), so the
    picture keeps the camera's pace. Smooth mode (globals.live_async_swap) is
    True, False, or "auto": where the swap model is too slow to keep up."""
    choice = modules.globals.live_async_swap
    if choice == "auto":
        from modules.processors.frame.face_swapper import live_needs_smooth
        return live_needs_smooth()
    return choice is True


def _look_now(have_face: bool, ahead: bool, age: float) -> bool:
    """Whether Live looks for the face in this frame: always without one, and
    while ahead of the camera; else once the last look is ``age`` old enough.
    Also where a look is slow: looking less often then (tried: at most half of
    the time, tests/live_replay.py --slow-ms 150 --slow-look-ms 100) gave 19
    pictures a second for 7, with the swap 45 px off a moving head for 2."""
    return not have_face or ahead or age >= DETECT_EVERY_S


def _carried_on(face, earlier, seen_at: float, now: float):
    """``face``, found in the frame shot at ``seen_at``, where it is at ``now``
    if it kept moving as it has since ``earlier``: (key points, camera time)
    of the look before. ``face`` itself when that cannot be told."""
    kps = getattr(face, "kps", None)
    if not isinstance(face, dict) or kps is None or earlier is None or earlier[0] is None:
        return face
    gap, lead = seen_at - earlier[1], now - seen_at
    if not (0 < gap <= CARRY_MAX_GAP_S and 0 < lead <= CARRY_MAX_LEAD_S):
        return face
    # Never further than the two looks were apart: two looks one frame apart,
    # carried three frames on, would triple the detector's own jitter.
    moved = (kps - earlier[0]) * min(lead / gap, 1.0)
    eyes = float(np.linalg.norm(kps[1] - kps[0]))
    if float(np.abs(moved).max()) > eyes:  # not a head moving: the detector changed faces
        return face
    shift = moved.mean(axis=0)
    carried = type(face)(face)  # a copy: the detection stays as it was found
    carried.kps = kps + moved
    if face.bbox is not None:
        carried.bbox = face.bbox + np.tile(shift, 2)
    if face.landmark_2d_106 is not None:  # the mouth mask's points
        carried.landmark_2d_106 = face.landmark_2d_106 + shift
    return carried


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps

    def _out_of_time(self, slack: float = 0.0) -> bool:
        """True once the trial is used up, having ended the session (the window closes, as when the camera goes
        silent). The picture at hand is then never shown: without its swap it would be the real face."""
        if licence.spend(slack):
            return False
        update_status(licence.status()["message"])
        self._stop.set()
        return True

    def run(self) -> None:
        from modules.processors.frame.face_swapper import LIVE_THREAD, forget_faces, occlusion_mask_ready
        frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
        # Swaps on this thread keep to Live's frame budget (face_swapper._boost)
        # and remember Live's faces apart from a file's (face_swapper._live).
        LIVE_THREAD.on = True
        forget_faces(live=True)  # whoever the last session showed is not who sits here now
        async_swapper = None
        face_lost_at = None
        face_seen_at = 0.0
        virtual_cam = None
        source_image = None
        last_source_key = None
        reported_source_error = None
        reported_frame_error = None
        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        cached_target_face = None
        cached_many_faces = None
        looked_at = 0.0     # camera time of the frame the face was last looked for in
        found_at = 0.0      # ... of the frame cached_target_face was found in
        earlier = None      # (key points, camera time) of the find before that one
        look_cost = 0.01    # seconds one look takes, averaged
        free_at = time.perf_counter()

        while not self._stop.is_set():
            try:
                shot = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue
            if self._out_of_time():
                break
            got_at = time.perf_counter()
            # A bare frame (no camera time with it) counts as shot now.
            frame, shot_at = shot if isinstance(shot, tuple) else (shot, got_at)
            # Waited for the camera longer than a look takes: looking is free.
            ahead = got_at - free_at > look_cost

            try:
                temp_frame = frame
                if modules.globals.live_mirror:
                    temp_frame = gpu_flip(temp_frame, 1)

                if not modules.globals.map_faces:
                    source_path = modules.globals.source_path
                    source_key = (source_path, tuple(modules.globals.source_paths))
                    if not source_path:
                        # Clearing the selection also invalidates cached and
                        # in-flight swaps before processing another frame.
                        source_image = None
                        last_source_key = None
                        reported_source_error = None
                        if async_swapper is not None:
                            async_swapper.clear()
                    elif source_key != last_source_key:
                        source_image = get_source_face(source_path)
                        if source_image is None:
                            # Clear the cached key along with the face. It keeps
                            # a source that is only transiently unreadable (still
                            # being written, on a volume that just went away) from
                            # being given up on, and it keeps a bad pick from
                            # sticking: with the key cached, A -> unreadable B -> A
                            # never reloaded A, so swapping stayed off. Retrying
                            # every frame is cheap (get_source_face caches by file
                            # time); the message is reported once per path so it
                            # cannot flood the status line.
                            last_source_key = None
                            if reported_source_error != source_path:
                                reported_source_error = source_path
                                update_status(
                                    f"Could not read a face from the source image: {source_path}"
                                )
                        else:
                            last_source_key = source_key
                            reported_source_error = None

                    if modules.globals.many_faces:
                        # Several faces are not told apart from one frame to
                        # the next, so none is carried on: look every time.
                        cached_target_face = None
                        earlier = None
                        cached_many_faces = detect_many_faces_fast(temp_frame)
                        target_face = None
                    elif _look_now(cached_target_face is not None, ahead, shot_at - looked_at):
                        look_from = time.perf_counter()
                        detected_face = detect_one_face_fast(temp_frame)
                        look_cost += 0.2 * (time.perf_counter() - look_from - look_cost)
                        if detected_face is not None:
                            earlier = (getattr(cached_target_face, "kps", None), found_at)
                            cached_target_face = detected_face
                            found_at = shot_at
                            face_seen_at = time.monotonic()
                        else:
                            earlier = None  # held where it was, not carried on
                            if (
                                not modules.globals.occlusion_mask
                                or not occlusion_mask_ready()
                                or time.monotonic() - face_seen_at > OCCLUDED_FACE_HOLD_S
                            ):
                                cached_target_face = None
                        looked_at = shot_at
                        cached_many_faces = None
                        target_face = cached_target_face
                    else:
                        target_face = _carried_on(cached_target_face, earlier, found_at, shot_at)

                    cached_faces = None
                    if cached_many_faces:
                        cached_faces = cached_many_faces
                    elif target_face is not None:
                        cached_faces = [target_face]

                    # Fast detection skips the 2d106 landmark model, but the mouth
                    # mask needs it. Attach landmarks on demand (computed once per
                    # detection cycle — the helper no-ops if already present).
                    if modules.globals.mouth_mask and cached_faces:
                        ensure_landmarks(temp_frame, cached_faces)

                    for fp in frame_processors:
                        if fp.NAME == "DLC.FACE-ENHANCER":
                            if modules.globals.fp_ui["face_enhancer"]:
                                temp_frame = fp.process_frame(
                                    None, temp_frame, detected_faces=cached_faces
                                )
                        elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                            if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                                temp_frame = fp.process_frame(
                                    None, temp_frame, detected_faces=cached_faces
                                )
                        elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                            if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                                temp_frame = fp.process_frame(
                                    None, temp_frame, detected_faces=cached_faces
                                )
                        elif fp.NAME == "DLC.FACE-SWAPPER":
                            swapped_bboxes = []
                            if modules.globals.many_faces and cached_many_faces:
                                result = temp_frame.copy()
                                for t_face in cached_many_faces:
                                    result = fp.swap_face(source_image, t_face, result)
                                    if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                        swapped_bboxes.append(t_face.bbox.astype(int))
                                temp_frame = result
                            elif target_face is not None:
                                if _swap_off_loop():
                                    if async_swapper is None:
                                        async_swapper = fp.AsyncLiveSwapper()
                                    temp_frame = async_swapper.swap(
                                        source_image, target_face, temp_frame
                                    )
                                else:
                                    temp_frame = fp.swap_face(
                                        source_image, target_face, temp_frame
                                    )
                                if (
                                    hasattr(target_face, "bbox")
                                    and target_face.bbox is not None
                                ):
                                    swapped_bboxes.append(target_face.bbox.astype(int))
                            temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                        else:
                            temp_frame = fp.process_frame(source_image, temp_frame)

                    # Once the face has been gone for a while, or async swap is
                    # switched off, the last async result is stale.
                    if cached_target_face is not None:
                        face_lost_at = None
                    elif face_lost_at is None:
                        face_lost_at = time.monotonic()
                    if async_swapper is not None and (
                        not _swap_off_loop()
                        or (
                            face_lost_at is not None
                            and time.monotonic() - face_lost_at > ASYNC_SWAP_FACE_LOSS_GRACE_S
                        )
                    ):
                        async_swapper.clear()
                else:
                    modules.globals.target_path = None
                    # Single-face state goes stale while map-faces runs: resume
                    # from a fresh detection and a fresh async result.
                    cached_target_face = None
                    cached_many_faces = None
                    earlier = None
                    if async_swapper is not None:
                        async_swapper.clear()
                    for fp in frame_processors:
                        if fp.NAME == "DLC.FACE-ENHANCER":
                            if modules.globals.fp_ui["face_enhancer"]:
                                temp_frame = fp.process_frame_v2(temp_frame)
                        elif fp.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                            fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                            if modules.globals.fp_ui.get(fp_key, False):
                                temp_frame = fp.process_frame_v2(temp_frame)
                        else:
                            temp_frame = fp.process_frame_v2(temp_frame)
            except Exception as error:
                # One bad step must not end this thread: that froze the
                # preview and the virtual camera on their last frame, with
                # nothing on the status line. Show the camera frame instead.
                temp_frame = frame
                if repr(error) != reported_frame_error:
                    reported_frame_error = repr(error)
                    traceback.print_exc()
                    update_status(f"The webcam picture is shown without the swap: {error} "
                                  "(details in the console)")

            if self._out_of_time(licence.SLACK_S):  # a swap above may have run out of time and left the real face
                break

            current_time = time.time()
            frame_count += 1
            if current_time - prev_time >= fps_update_interval:
                fps = frame_count / (current_time - prev_time)
                frame_count = 0
                prev_time = current_time

            # Virtual camera output, before the FPS overlay is drawn. None =
            # not opened yet, False = failed this session (reported once).
            if modules.globals.virtual_camera and virtual_cam is not False:
                try:
                    if virtual_cam is None:
                        import pyvirtualcam
                        virtual_cam = pyvirtualcam.Camera(
                            width=temp_frame.shape[1], height=temp_frame.shape[0],
                            fps=round(self._fps) or 30,
                            fmt=pyvirtualcam.PixelFormat.BGR,
                        )
                        update_status(f"In Zoom, Meet or Teams, choose the camera '{virtual_cam.device}'.")
                    virtual_cam.send(np.ascontiguousarray(temp_frame))
                except Exception as e:
                    update_status(f"'Show it in Zoom, Meet, Teams' is not working (no virtual camera): {e}")
                    if virtual_cam:
                        virtual_cam.close()
                    virtual_cam = False
            elif not modules.globals.virtual_camera:
                # Also clears a failed state, so switching back on retries.
                if virtual_cam:
                    virtual_cam.close()
                virtual_cam = None

            if modules.globals.show_fps:
                cv2.putText(
                    temp_frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                )

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass
            free_at = time.perf_counter()

        if async_swapper is not None:
            async_swapper.close()
        if virtual_cam:
            virtual_cam.close()


def _end_cloud_session_not_chosen() -> bool:
    """Closes the preview when it runs a cloud model that is no longer the one
    chosen: it would go on sending the camera and costing money behind a window
    that says otherwise. Its worker ends the session and says what it cost."""
    preview = _WEBCAM_PREVIEW
    if (preview is not None and preview.isVisible() and preview.cloud_model
            and preview.cloud_model != modules.globals.cloud_model):
        preview.close()
        return True
    return False


class _CloudWorker(QThread):
    """Live through a cloud model (modules.cloud) in place of _ProcessingWorker:
    camera frames go up and the model's pictures come back. Until the first one
    arrives the preview and the virtual camera show a notice and never the
    camera picture, which would be the real face."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps

    def run(self) -> None:
        import asyncio
        from modules import cloud
        width, height = modules.globals.capture_resolution
        virtual_cam = None  # None = not opened yet, False = failed this session (said once)

        def show(frame: np.ndarray) -> None:
            nonlocal virtual_cam
            if modules.globals.live_mirror:
                frame = cv2.flip(frame, 1)
            if modules.globals.virtual_camera and virtual_cam is not False:
                try:
                    if virtual_cam is None:
                        import pyvirtualcam
                        virtual_cam = pyvirtualcam.Camera(width=width, height=height, fps=round(self._fps) or 30,
                                                          fmt=pyvirtualcam.PixelFormat.BGR)
                    out = frame
                    if frame.shape[:2] != (height, width):
                        # The model chooses its own picture size and the virtual camera keeps
                        # one: fitted inside it with dark edges, not stretched.
                        fit = min(width / frame.shape[1], height / frame.shape[0])
                        small = cv2.resize(frame, (max(1, round(frame.shape[1] * fit)),
                                                   max(1, round(frame.shape[0] * fit))))
                        out = np.zeros((height, width, 3), np.uint8)
                        y, x = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
                        out[y:y + small.shape[0], x:x + small.shape[1]] = small
                    virtual_cam.send(np.ascontiguousarray(out))
                except Exception as e:
                    update_status(f"'Show it in Zoom, Meet, Teams' is not working (no virtual camera): {e}")
                    if virtual_cam:
                        virtual_cam.close()
                    virtual_cam = False
            elif not modules.globals.virtual_camera:  # switched off meanwhile; on again tries afresh
                if virtual_cam:
                    virtual_cam.close()
                virtual_cam = None
            try:
                self._pq.put_nowait(frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                    self._pq.put_nowait(frame)
                except (queue.Empty, queue.Full):
                    pass

        # True before and after the cost starts (the main window says which).
        text, font = "Waiting for the cloud model's picture...", cv2.FONT_HERSHEY_SIMPLEX
        size = min(1.2, 1.2 * (width - 80) / cv2.getTextSize(text, font, 1.2, 2)[0][0])
        notice = np.zeros((height, width, 3), np.uint8)
        cv2.putText(notice, text, (40, height // 2), font, size, (230, 230, 230), 2)
        show(cv2.flip(notice, 1) if modules.globals.live_mirror else notice)  # show() mirrors it back: readable
        # Not asyncio.run: at its end that waits for a key exchange still on its way (up
        # to 30 s on a stalled network), and the window waits for this thread when it closes.
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(
                cloud.live(modules.globals.cloud_model, cloud.key(), modules.globals.source_path,
                           self._cq, show, self._stop, update_status, modules.globals.cloud_minutes))
        except Exception as error:
            traceback.print_exc()
            update_status(f"The cloud model could not run: {error}")
        finally:
            loop.close()
            if virtual_cam:
                virtual_cam.close()
            self._stop.set()  # the session is over, so the preview closes (its _tick sees this)


class WebcamPreviewWindow(QWidget):
    def __init__(self, camera_index: int):
        super().__init__()
        self.camera_index = camera_index
        self.cloud_model = modules.globals.cloud_model
        self.resolution = tuple(modules.globals.capture_resolution)
        self.setWindowTitle("Live Preview")
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        try:
            self._cap = VideoCapturer(camera_index)
        except Exception as error:  # Windows: the camera was unplugged since the list was made
            update_status(f"Camera not found ({error}). Plug it in and restart the app.")
            QTimer.singleShot(0, self.close)
            return
        req_w, req_h = modules.globals.capture_resolution
        if not self._cap.start(req_w, req_h, 60):
            update_status("Could not start the camera. Is another app using it?")
            QTimer.singleShot(0, self.close)
            return

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        # One slot: the loop always takes the newest picture. A second slot
        # only made every frame one camera frame older on a busy machine.
        self._capture_queue: queue.Queue = queue.Queue(maxsize=1)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event
        )
        worker = _CloudWorker if self.cloud_model else _ProcessingWorker
        self._processing_worker = worker(
            self._capture_queue, self._processed_queue, self._stop_event, camera_fps
        )
        self._capture_worker.start()
        self._processing_worker.start()

        # Poll at ~2x camera fps so we never block but also don't burn CPU.
        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        if FRAME_SINK is not None:
            FRAME_SINK(bgr_frame)
            return
        # In the screen's own pixels: sized in points, a Retina or 150%-scaled
        # screen stretched the picture to twice the pixels and showed it soft.
        ratio = self.devicePixelRatioF()
        bgr_frame = fit_image_to_size(bgr_frame, round(self.width() * ratio), round(self.height() * ratio))
        pixmap = _bgr_to_qpixmap(bgr_frame)
        pixmap.setDevicePixelRatio(ratio)
        self._image_label.setPixmap(pixmap)

    def closeEvent(self, event) -> None:
        # __init__ can bail out before these exist (e.g. the camera fails to open),
        # and closeEvent still runs.
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        # Shutdown has to actually complete. Qt aborts the process when a
        # running QThread is destroyed, and holding a straggler in a module
        # global only moves that abort to interpreter exit. Both loops re-check
        # the stop flag between bounded operations (a camera read, a 50ms queue
        # get, one inference), so waiting terminates; a first-time model load
        # is simply slow, which is what the grace period absorbs quietly.
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(WORKER_SHUTDOWN_GRACE_MS):
                print(
                    f"[webcam] still waiting for {name[1:]} to stop...",
                    flush=True,
                )
                worker.wait()
        # Only now: releasing the capture while the capture thread could still
        # be inside cap.read() is not safe.
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
            if _MAIN is not None:
                _MAIN._show_cloud()  # Smooth mode and Show speed: off now if a cloud model was chosen meanwhile
        event.accept()


def _open_webcam_preview(camera_index: int) -> None:
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.close()
    _WEBCAM_PREVIEW = WebcamPreviewWindow(camera_index)
    _WEBCAM_PREVIEW.show()


# ─── mapper dialogs (image/video + live) ────────────────────────────────


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).resize(
        (MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE), Image.LANCZOS
    )
    return _pil_to_qpixmap(image)


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        super().__init__(_MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, POPUP_HEIGHT)
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(_("Submit"))
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(_("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)

            src_label = QLabel(f"S-{row}")
            src_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            src_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            src_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(src_label, row, 1)
            if "source" in item:
                src_label.setPixmap(_make_thumb(item["source"]["cv2"]))
                src_label.setText("")

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            tgt_label = QLabel(f"T-{row}")
            tgt_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            tgt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tgt_label.setStyleSheet("border: 1px solid #555;")
            grid.addWidget(tgt_label, row, 3)
            if "target" in item:
                tgt_label.setPixmap(_make_thumb(item["target"]["cv2"]))
                tgt_label.setText("")

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": bare_forehead(cv2_img, face),
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: int, mapping: list):
        super().__init__(_MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_LIVE_WIDTH, POPUP_LIVE_HEIGHT)
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (_("Add"), self._on_add),
            (_("Clear"), self._on_clear),
            (_("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(_("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)

            src_label = QLabel(f"S-{row}")
            src_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            src_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            src_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(src_label, row, 1)
            if "source" in item:
                src_label.setPixmap(_make_thumb(item["source"]["cv2"]))
                src_label.setText("")

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            btn_t = QPushButton(_("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)

            tgt_label = QLabel(f"T-{row}")
            tgt_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            tgt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tgt_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(tgt_label, row, 4)
            if "target" in item:
                tgt_label.setPixmap(_make_thumb(item["target"]["cv2"]))
                tgt_label.setText("")

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": bare_forehead(cv2_img, face) if kind == "source" else face,  # a target is matched by its identity as read
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if _refused():
            return
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: int, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


# ─── entry point ─────────────────────────────────────────────────────────


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, _LIVE_MAPPER):
        if win is None:
            continue
        try:
            win.close()
        except Exception:
            pass


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility."""

    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    _LANG = LanguageManager(lang)
    if QApplication.instance() is None:
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    _APP.setStyleSheet(QSS)

    _BRIDGE = _UIBridge()
    def _destroy_with_cleanup(*args, **kwargs):
        # core.destroy() ends in a bare quit(), which raises SystemExit and tears
        # the interpreter down without unwinding Qt. Destroying a running QThread
        # is fatal in Qt, so stop the live-preview workers before that happens.
        _close_live_windows()
        return destroy(*args, **kwargs)

    _MAIN = MainWindow(start, _destroy_with_cleanup)
    _PREVIEW = PreviewWindow()

    # Route status updates onto the UI thread regardless of caller.
    _BRIDGE.statusChanged.connect(_MAIN.set_status)

    return _Window(_APP, _MAIN)
