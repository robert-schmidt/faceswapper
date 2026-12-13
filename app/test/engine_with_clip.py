"""The engine with a recorded clip in place of the camera, for the app's tests (e2e.mjs):
no camera is switched on, and everything else is the real thing.

    python engine_with_clip.py <clip.mp4> --engine
"""
import os
import runpy
import sys
import time

clip_path = sys.argv.pop(1)
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)

import cv2  # noqa: E402

import modules.ui as ui  # noqa: E402
from modules.processors.frame import face_swapper as swapper  # noqa: E402


class Clip:
    """Stands in for modules.video_capture.VideoCapturer: the clip, over and over, at the camera's pace."""

    def __init__(self, device_index=0):
        self._clip = cv2.VideoCapture(clip_path)
        self.actual_width = int(self._clip.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self._clip.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = 30.0
        self._due = None

    def start(self, width=0, height=0, fps=0):
        return self._clip.isOpened()

    def read(self):
        self._due = (self._due or time.perf_counter()) + 1 / self.actual_fps
        time.sleep(max(0.0, self._due - time.perf_counter()))
        done, frame = self._clip.read()
        if not done:
            self._clip.set(cv2.CAP_PROP_POS_FRAMES, 0)
            done, frame = self._clip.read()
        return done, frame

    def release(self):
        self._clip.release()


def paste(*args, **kwargs):
    """Says once that the swap model's face went into a picture: the test's proof that what it sees is a swap."""
    if not _pasted:
        _pasted.append(True)
        print("TEST a swapped face was drawn into the picture", flush=True)
    return _paste(*args, **kwargs)


_paste, _pasted = swapper.paste_swapped_face, []
swapper.paste_swapped_face = paste
ui.VideoCapturer = Clip
ui.get_available_cameras = lambda: ([0], ["Test camera"])
sys.argv[0] = os.path.join(root, "run.py")
runpy.run_path(sys.argv[0], run_name="__main__")
