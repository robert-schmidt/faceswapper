"""End-to-end check with the real models (first run downloads about 1 GB).

Swaps a face that has an object over the mouth and checks that the occlusion
mask leaves the object alone while the rest of the face is still swapped.
Also prints which occluder models this machine was given and how fast it is.

    python tests/e2e_swap.py [cpu|cuda|coreml|dml ...]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import licensed  # noqa
import modules.globals  # noqa: E402
from modules.core import decode_execution_providers  # noqa: E402

modules.globals.headless = True
modules.globals.execution_providers = decode_execution_providers([sys.argv[1] if len(sys.argv) > 1 else "cpu"])
print("providers:", modules.globals.execution_providers)

from modules.face_analyser import get_one_face  # noqa: E402
from modules.processors.frame import face_swapper  # noqa: E402

MEDIA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")


def first_frame(name):
    return cv2.cvtColor(np.array(Image.open(os.path.join(MEDIA, name)).convert("RGB")), cv2.COLOR_RGB2BGR)


assert face_swapper.pre_check(), "model download failed"
source = get_one_face(first_frame("live_show.gif"))
frame = cv2.resize(first_frame("ludwig.gif"), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
target = get_one_face(frame)
assert source is not None and target is not None, "no face found in the sample media"

# A flat grey bar over the mouth, like a phone or a mug held in front of it.
left_eye, right_eye, _nose, left_mouth, right_mouth = target.kps
eye_dist = float(np.linalg.norm(right_eye - left_eye))
cx, cy = (left_mouth + right_mouth) / 2
x0, x1 = int(cx - 0.9 * eye_dist), int(cx + 0.9 * eye_dist)
y0, y1 = int(cy - 0.3 * eye_dist), int(cy + 0.4 * eye_dist)
frame[y0:y1, x0:x1] = (120, 120, 120)
ex0, ex1 = int(left_eye[0]), int(right_eye[0])
ey0, ey1 = int(left_eye[1] - 0.15 * eye_dist), int(left_eye[1] + 0.15 * eye_dist)


def change(result, ys, xs):
    return float(np.abs(result[ys, xs].astype(int) - frame[ys, xs].astype(int)).mean())


results = {}
for mask_on in (False, True):
    modules.globals.occlusion_mask = mask_on
    face_swapper.swap_face(source, target, frame.copy())  # warm-up
    start = time.perf_counter()
    for _ in range(5):
        result = face_swapper.swap_face(source, target, frame.copy())
    ms = (time.perf_counter() - start) / 5 * 1000
    bar = change(result, slice(y0 + 4, y1 - 4), slice(x0 + 4, x1 - 4))
    eyes = change(result, slice(ey0, ey1), slice(ex0, ex1))
    results[mask_on] = (bar, eyes)
    print(f"occlusion mask {'on ' if mask_on else 'off'}: {ms:6.1f} ms per swap | change on the bar {bar:5.1f} | change around the eyes {eyes:5.1f}")

# inswapper_128 paints about 12 levels over the bar; HyperSwap, trained with a
# mask loss, keeps much of it by itself (about 4), so the bar is checked at 2.
assert results[False][0] > 2.0, "without the mask the swap should paint over the bar"
assert results[True][0] < 1.5, "with the mask the bar must keep its own pixels"
assert results[True][1] > 2.0, "with the mask the visible face must still be swapped"
print("OK")
