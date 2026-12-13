"""The window a webcam user sees, and what it remembers between starts.

Runs under Qt's offscreen platform, in a temporary working folder so the
settings file read and written is never the user's own.
"""
import copy
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402

_HOME = os.getcwd()
_FOLDER = None
_APP = None


def setUpModule():
    global _FOLDER, _APP
    _FOLDER = tempfile.TemporaryDirectory()
    os.chdir(_FOLDER.name)
    _APP = QApplication.instance() or QApplication([])


def tearDownModule():
    os.chdir(_HOME)
    _FOLDER.cleanup()


def _saved(state):
    with open(ui.SETTINGS_FILE, "w") as handle:
        json.dump(state, handle)


class SettingsTest(unittest.TestCase):
    def setUp(self):
        # Every setting the file can change, put back after each test.
        keys = (*ui._DEFAULTS, "source_path", "source_paths", "mouth_mask", "mouth_mask_size")
        before = {key: getattr(modules.globals, key) for key in keys}
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in before.items()])
        self.addCleanup(lambda: os.path.exists(ui.SETTINGS_FILE) and os.remove(ui.SETTINGS_FILE))

    def test_what_was_chosen_comes_back(self):
        photo = os.path.join(os.getcwd(), "face.png")
        open(photo, "wb").close()
        modules.globals.source_path, modules.globals.source_paths = photo, [photo, "gone.png"]
        modules.globals.camera_name = "USB Camera"
        modules.globals.live_async_swap = False
        modules.globals.show_fps = True
        modules.globals.tuned = {"live_256@CUDAExecutionProvider": True}
        ui.save_switch_states()
        modules.globals.source_path, modules.globals.source_paths = None, []
        modules.globals.camera_name, modules.globals.live_async_swap = "", "auto"
        modules.globals.show_fps, modules.globals.tuned = False, {}
        ui.load_switch_states()
        self.assertEqual(modules.globals.source_paths, [photo])  # the photo that is gone is left out
        self.assertEqual(modules.globals.source_path, photo)
        self.assertEqual(modules.globals.camera_name, "USB Camera")
        self.assertIs(modules.globals.live_async_swap, False)    # a choice made in this version: kept
        self.assertTrue(modules.globals.show_fps)
        self.assertEqual(modules.globals.tuned, {"live_256@CUDAExecutionProvider": True})

    def test_a_file_from_before_automatic_smooth_mode(self):
        # It holds false for "never touched", which must not switch Automatic off...
        modules.globals.live_async_swap = "auto"
        _saved({"live_async_swap": False, "occlusion_mask": True})
        ui.load_switch_states()
        self.assertEqual(modules.globals.live_async_swap, "auto")
        # ...while a tester who had switched it on keeps it on.
        _saved({"live_async_swap": True})
        ui.load_switch_states()
        self.assertIs(modules.globals.live_async_swap, True)

    def test_a_damaged_file_changes_nothing(self):
        modules.globals.live_async_swap, modules.globals.det_size = "auto", 640
        modules.globals.tuned, modules.globals.camera_name = {}, ""
        modules.globals.source_path, modules.globals.occlusion_mask = None, True
        modules.globals.capture_resolution = (1280, 720)
        for content in ("not json", "[1, 2]", json.dumps({
                "settings": 2, "live_async_swap": "sometimes", "det_size": 999, "occlusion_mask": "yes",
                "capture_resolution": [0, -5], "tuned": "fast", "camera_name": 7, "source_paths": "a.png",
                "fp_ui": ["face_enhancer"]})):
            with open(ui.SETTINGS_FILE, "w") as handle:
                handle.write(content)
            ui.load_switch_states()
            self.assertEqual(modules.globals.live_async_swap, "auto")
            self.assertEqual(modules.globals.det_size, 640)
            self.assertEqual(modules.globals.capture_resolution, (1280, 720))
            self.assertIs(modules.globals.occlusion_mask, True)
            self.assertEqual(modules.globals.tuned, {})
            self.assertEqual(modules.globals.camera_name, "")
            self.assertIsNone(modules.globals.source_path)

    def test_what_this_run_decided_survives_the_window_s_own_load(self):
        # core loads the settings, the models are timed, then the window loads
        # them again: that second load dropped what had just been decided.
        _saved({"settings": 2, "tuned": {"live_256@CUDAExecutionProvider": True}})
        modules.globals.tuned = {}
        ui.load_switch_states()
        modules.globals.tuned["second_mask@CUDAExecutionProvider"] = False  # preload_models
        ui.load_switch_states()
        self.assertEqual(modules.globals.tuned, {"live_256@CUDAExecutionProvider": True,
                                                 "second_mask@CUDAExecutionProvider": False})

    def test_a_new_install_starts_on_the_recommended_settings(self):
        modules.globals.keep_fps = False  # what argparse leaves when --keep-fps is not given
        ui.load_switch_states()           # no settings file yet
        self.assertEqual(modules.globals.keep_fps, ui._DEFAULTS["keep_fps"])
        _saved({"settings": 2, "keep_fps": False})
        ui.load_switch_states()
        self.assertFalse(modules.globals.keep_fps)  # switched off in the window: stays off

    def test_a_save_that_fails_leaves_the_file_as_it_was(self):
        _saved({"settings": 2, "show_fps": True})
        with patch.object(ui.json, "dumps", side_effect=ValueError("circular")):
            ui.save_switch_states()
        with open(ui.SETTINGS_FILE) as handle:
            self.assertEqual(json.load(handle), {"settings": 2, "show_fps": True})

    def test_a_photo_given_on_the_command_line_wins(self):
        photo = os.path.join(os.getcwd(), "saved.png")
        open(photo, "wb").close()
        _saved({"source_paths": [photo]})
        modules.globals.source_path, modules.globals.source_paths = "given.png", ["given.png"]
        ui.load_switch_states()
        self.assertEqual(modules.globals.source_path, "given.png")


class WindowTest(unittest.TestCase):
    def setUp(self):
        keys = (*ui._DEFAULTS, "opacity", "sharpness", "source_path", "source_paths")
        before = {key: copy.deepcopy(getattr(modules.globals, key)) for key in keys}  # fp_ui is changed in place
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in before.items()])

    def _window(self):
        with patch.object(ui, "load_switch_states"):
            main = ui.MainWindow(lambda: None, lambda *a, **k: None)
        self.addCleanup(main.deleteLater)
        return main

    def test_a_webcam_user_sees_three_steps_and_nothing_to_choose(self):
        modules.globals.show_more = False
        main = self._window()
        main.show()
        self.assertTrue(main._more.isHidden())
        for step in (main.btn_select_source, main.cb_camera, main.btn_live):
            self.assertTrue(step.isVisible())
        self.assertFalse(main.cb_swap_model.isVisible())
        main.btn_more.click()
        self.assertTrue(main.cb_swap_model.isVisible())
        self.assertTrue(modules.globals.show_more)  # and it opens that way next time

    def test_a_photo_that_cannot_be_read_does_not_stop_the_window(self):
        # Remembered by its name alone, a cut-off download raised inside the
        # window's constructor: no window at any start until the file was deleted.
        photo = os.path.join(os.getcwd(), "cut-off.jpg")
        with open(photo, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xe0 not a picture")
        modules.globals.source_path, modules.globals.source_paths = photo, [photo]
        main = self._window()
        self.assertIsNone(modules.globals.source_path)  # not chosen: step 1 asks for a photo
        self.assertEqual(modules.globals.source_paths, [])
        self.assertTrue(main.source_label.pixmap().isNull())

    def test_the_window_is_as_wide_as_its_page_at_any_font(self):
        # With Linux's default font the page was wider than the window: a sideways scroll bar.
        _APP.setStyleSheet(ui.QSS + " QWidget { font-size: 14pt; }")
        self.addCleanup(_APP.setStyleSheet, "")
        modules.globals.show_more = True
        main = self._window()
        main.show()
        page = main.centralWidget().widget().minimumSizeHint().width()
        self.assertGreater(page, ui.ROOT_WIDTH)  # or this checks nothing
        self.assertGreaterEqual(main.width(), min(page, main.screen().availableGeometry().width()))

    def test_the_mouse_wheel_scrolls_the_page_not_a_setting(self):
        # One notch over 'Swap strength' changed it, and over 'Face model' on
        # Windows it started a 500 MB download, while scrolling the options.
        main = self._window()
        main.show()

        def notch(widget):
            event = QWheelEvent(QPointF(5, 5), QPointF(widget.mapToGlobal(QPoint(5, 5))), QPoint(0, 0),
                                QPoint(0, -120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(widget, event)

        notch(main.s_transparency)
        self.assertEqual(main.s_transparency.value(), 100)
        with patch.object(main.s_transparency, "hasFocus", lambda: True):  # once it was clicked
            notch(main.s_transparency)
        self.assertLess(main.s_transparency.value(), 100)

    def test_options_kept_from_before_are_not_hidden_without_a_word(self):
        for key, value in ui._DEFAULTS.items():  # whatever another test file left behind
            setattr(modules.globals, key, copy.deepcopy(value))
        main = self._window()
        self.assertIn("not needed", main.btn_more.text())
        modules.globals.poisson_blend = True  # e.g. switched on in an earlier version
        main = self._window()
        self.assertIn("changed", main.btn_more.text())

    def test_back_to_recommended_settings(self):
        main = self._window()
        main.sw_poisson.setChecked(True)   # through the window, so that it shows them
        main.cb_smooth.setCurrentIndex(1)
        main.cb_resolution.setCurrentIndex(0)
        with patch.object(ui, "get_frame_processors_modules", lambda *_: []):
            main.cb_enhancer.setCurrentText("GFPGAN")
        main.s_transparency.setValue(40)
        main.s_sharpness.setValue(30)
        modules.globals.tuned = {"smooth:inswapper_128@CPUExecutionProvider": True}
        modules.globals.virtual_camera = True
        self.assertEqual((modules.globals.poisson_blend, modules.globals.live_async_swap), (True, True))
        self.assertEqual(modules.globals.capture_resolution, (640, 480))
        self.assertTrue(modules.globals.fp_ui["face_enhancer"])
        with patch.object(ui, "update_status", lambda *_: None):
            main.btn_reset.click()
        self.assertFalse(modules.globals.poisson_blend)
        self.assertEqual(modules.globals.live_async_swap, "auto")
        self.assertEqual(modules.globals.capture_resolution, ui._DEFAULTS["capture_resolution"])
        self.assertFalse(any(modules.globals.fp_ui.values()))
        self.assertEqual(modules.globals.tuned, {})          # this machine is measured afresh
        self.assertEqual((modules.globals.opacity, modules.globals.sharpness), (1.0, 0.0))
        self.assertTrue(modules.globals.virtual_camera)      # a set-up, not an option: kept
        self.assertEqual(main.cb_smooth.currentIndex(), 0)   # and the window shows it
        self.assertEqual(main.cb_enhancer.currentText(), "None")
        self.assertEqual(main.s_transparency.value(), 100)
        with open(ui.SETTINGS_FILE) as handle:
            self.assertEqual(json.load(handle)["live_async_swap"], "auto")

    def test_the_title_names_this_app_and_its_build(self):
        import modules.metadata
        main = self._window()
        self.assertTrue(main.windowTitle().startswith(f"faceswapper {modules.metadata.version}"))


if __name__ == "__main__":
    unittest.main()
