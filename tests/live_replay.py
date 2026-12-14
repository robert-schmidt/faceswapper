"""Replay frames through the app's real live loop at camera pace and measure
what a viewer would see: pictures per second, delay, and how far the swap is
drawn from where the face really is. Loads the real models; not part of the
unit tests. The numbers in README.md come from it.

    python tests/live_replay.py --clip talking_head.mp4 --source face.jpg --case pan --provider coreml

--slow-ms 150 stands in for a slow computer; --repo <other checkout> measures
another version of the app with the same frames.

still: one frame repeated with fresh sensor noise (truth: the face does not move)
pan:   the same frame slid/zoomed/rotated on a known path (truth: known exactly)
clip:  the recorded clip (truth: the detector on every frame, smoothed both ways)
cover: the clip with a grey card sliding across the face and back; or, with
       --cover-picture hand.png --cover-eyes 518,346,598,337, with that picture
       (a hand cut out, see-through around it) coming up from under the chin to
       over one eye and going back, held where it was held in front of the face
       whose eyes were at those two points of it

The window's workers, queues and timer are the app's own (WebcamPreviewWindow
with the camera replaced). Only the display step is replaced by a recorder.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

p = argparse.ArgumentParser()
p.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p.add_argument("--case", default="clip", choices=["still", "pan", "clip", "cover"])
p.add_argument("--clip", required=True, help="a video of one person facing the camera")
p.add_argument("--source", required=True, help="the face photo to swap in")
p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--fps", type=float, default=30.0)
p.add_argument("--size", default="1280x720")
p.add_argument("--async-swap", default="default", choices=["default", "on", "off"])
p.add_argument("--mask", type=int, default=1)
p.add_argument("--provider", default="coreml")
p.add_argument("--out", default="")
p.add_argument("--dump", default="", help="directory for a few output frames and an mp4")
p.add_argument("--label", default="")
p.add_argument("--slow-ms", type=float, default=0.0, help="add this to every swap pass: a slower computer")
p.add_argument("--slow-look-ms", type=float, default=0.0, help="add this to every face search: a slow processor")
p.add_argument("--set", action="append", default=[], help="NAME=VALUE: a modules.ui constant for this run")
p.add_argument("--cover-picture", default="", help="cover: a picture with an alpha channel in place of the grey card")
p.add_argument("--cover-eyes", default="", help="x1,y1,x2,y2: the eyes of the face that picture covered, in the picture")
args = p.parse_args()

sys.path.insert(0, args.repo)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
if os.path.exists(os.path.join(args.repo, "modules", "licence.py")):  # a version from before the trial has none
    sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
    import licensed  # noqa
from modules.core import decode_execution_providers  # noqa: E402

modules.globals.execution_providers = decode_execution_providers([args.provider])
modules.globals.frame_processors = ["face_swapper"]
modules.globals.source_path = args.source
modules.globals.source_paths = [args.source]
modules.globals.occlusion_mask = bool(args.mask)
modules.globals.many_faces = False
modules.globals.map_faces = False
modules.globals.show_fps = False
modules.globals.virtual_camera = False
if args.async_swap != "default":
    modules.globals.live_async_swap = args.async_swap == "on"

import modules.ui as ui  # noqa: E402
ui.save_switch_states = lambda: None  # a measuring run never writes anybody's settings
from insightface.utils import face_align  # noqa: E402
from modules import face_analyser  # noqa: E402
from modules.processors.frame import face_swapper  # noqa: E402

W, H = (int(v) for v in args.size.split("x"))
N = int(args.seconds * args.fps)
rng = np.random.default_rng(7)
BITS, BLOCK = 16, 8


def stamp(frame, index):
    for b in range(BITS):
        frame[0:BLOCK, b * BLOCK:(b + 1) * BLOCK] = 255 if (index >> b) & 1 else 0
    return frame


def read_stamp(frame):
    return sum(1 << b for b in range(BITS)
               if frame[0:BLOCK, b * BLOCK:(b + 1) * BLOCK].mean() > 127)


# ── frames ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(args.clip)
clip_frames = []
while len(clip_frames) < (N if args.case in ("clip", "cover") else 61):
    ok, f = cap.read()
    if not ok:
        break
    clip_frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
cap.release()
assert clip_frames, "no frames in the clip"
base = clip_frames[min(60, len(clip_frames) - 1)]


def noisy(img):
    return np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)


def pan_matrix(i):
    """Known motion: sway 160 px (2 s period, peak about 500 px/s), bob, zoom, tilt."""
    dx = 160 * np.sin(2 * np.pi * i / 60)
    dy = 40 * np.sin(2 * np.pi * i / 45)
    scale = 1 + 0.08 * np.sin(2 * np.pi * i / 90)
    angle = 5 * np.sin(2 * np.pi * i / 75)
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
    m[:, 2] += (dx, dy)
    return m


frames, motion = [], []
for i in range(N):
    if args.case == "still":
        f, m = noisy(base), np.float64([[1, 0, 0], [0, 1, 0]])
    elif args.case == "pan":
        m = pan_matrix(i)
        f = noisy(cv2.warpAffine(base, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    else:
        f, m = clip_frames[i % len(clip_frames)].copy(), None
    frames.append(f)
    motion.append(m)

# ── models, as Live loads them ──────────────────────────────────────────
t0 = time.perf_counter()
fa = face_analyser.get_face_analyser()
assert face_swapper.get_face_swapper() is not None
if modules.globals.occlusion_mask:
    face_swapper.get_occluders()
source_face = face_analyser.get_source_face(args.source)
assert source_face is not None, "no face in the source photo"
load_s = time.perf_counter() - t0
notes = dict(face_swapper.STATUS_NOTES)


def frame_kps(frame):
    """Key points as the live loop gets them (same detector, same convention)."""
    boxes, kpss = fa.det_model.detect(frame, max_num=0, metric="default")
    if boxes.shape[0] == 0:
        return None
    return kpss[int(boxes[:, 0].argmin())]


# ── truth ───────────────────────────────────────────────────────────────
if args.case in ("still", "pan"):
    base_kps = np.mean([frame_kps(noisy(base)) for _ in range(12)], axis=0)
    truth = [(np.c_[base_kps, np.ones(5)] @ m.T).astype(np.float32) for m in motion]
else:
    raw = [frame_kps(f) for f in frames]
    for i, k in enumerate(raw):  # a miss takes its neighbour's value
        if k is None:
            raw[i] = raw[i - 1] if i and raw[i - 1] is not None else next(r for r in raw if r is not None)
    raw = np.asarray(raw, np.float32)
    kernel = np.array([1, 2, 3, 2, 1], np.float32) / 9  # zero-phase: no lag
    padded = np.pad(raw, ((2, 2), (0, 0), (0, 0)), mode="edge")
    truth = list(sum(kernel[j] * padded[j:j + len(raw)] for j in range(5)))

if args.case == "cover":
    # A grey card slides across the face and back (frames 90..210): the detector
    # loses the face under it. Truth stays the uncovered key points.
    cover = cv2.imread(args.cover_picture, cv2.IMREAD_UNCHANGED) if args.cover_picture else None
    if args.cover_picture and (cover is None or cover.ndim != 3 or cover.shape[2] != 4):
        sys.exit(f"--cover-picture: no picture with a see-through part could be read from {args.cover_picture}")
    for i in range(N):
        t = (i - 90) / 120.0
        if 0 <= t <= 1:
            k = truth[i]
            iod = float(np.linalg.norm(k[1] - k[0]))
            if cover is not None:
                a, b = np.float32(args.cover_eyes.split(",")).reshape(2, 2)
                turn = complex(*(k[1] - k[0])) / complex(*(b - a))  # size and turn, as one complex number
                A = np.float32([[turn.real, -turn.imag, 0], [turn.imag, turn.real, 0]])
                A[:, 2] = k[0] - A[:, :2] @ a + [0, (1.6 - 1.85 * (1 - abs(2 * t - 1))) * iod]
                laid = cv2.warpAffine(cover, A, (W, H))
                see = laid[..., 3:].astype(np.float32) / 255
                frames[i][:] = np.rint(frames[i] * (1 - see) + laid[..., :3] * see)
                continue
            cx = k[2][0] + (abs(2 * t - 1) * 2 - 1) * 2.0 * iod
            y0, y1 = int(k[0][1] - 0.2 * iod), int(k[3][1] + 0.5 * iod)
            x0, x1 = int(cx - 0.9 * iod), int(cx + 0.9 * iod)
            frames[i][max(0, y0):y1, max(0, x0):x1] = (128, 128, 128)

for i, f in enumerate(frames):
    stamp(f, i)

all_k = np.asarray(truth)
iod_px = float(np.mean(np.linalg.norm(all_k[:, 1] - all_k[:, 0], axis=1)))
pad = 0.9 * iod_px
rx0, ry0 = int(max(0, all_k[..., 0].min() - pad)), int(max(BLOCK + 2, all_k[..., 1].min() - 1.2 * pad))
rx1, ry1 = int(min(W, all_k[..., 0].max() + pad)), int(min(H, all_k[..., 1].max() + pad))

TEMPLATE = face_align.arcface_dst.astype(np.float32)  # 112-px canonical points


def template_in_frame(M, size):
    """Where the swap's canonical key points land in the frame under alignment M."""
    pts = TEMPLATE * (size / 112.0)
    if size % 128 == 0:
        pts = TEMPLATE * (size / 128.0) + (8.0 * size / 128.0, 0)
    IM = cv2.invertAffineTransform(M)
    return np.c_[pts, np.ones(5)] @ IM.T


def truth_template(kps, size=128):
    return template_in_frame(face_align.estimate_norm(kps, size), size)


# ── the fake camera ─────────────────────────────────────────────────────
read_at = {}


class ReplayCapture:
    def __init__(self, device_index=0):
        self.actual_width, self.actual_height, self.actual_fps = W, H, args.fps
        self._i = 0
        self._t0 = None

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        if self._t0 is None:
            self._t0 = time.perf_counter()
        if self._i >= len(frames):
            time.sleep(0.02)
            return False, None
        due = self._t0 + self._i / args.fps
        delay = due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        i = self._i
        self._i += 1
        read_at[i] = time.perf_counter()
        return True, frames[i].copy()

    def release(self):
        pass


pastes = {}  # frame index -> (M, size)
if args.slow_ms:
    # On CoreML both paths (insightface's get and _swap_aligned_face) run this session.
    _session = face_swapper.get_face_swapper().session
    _run = _session.run
    if getattr(face_swapper.get_face_swapper(), "dlc_pass_ms", None) is not None:
        face_swapper.get_face_swapper().dlc_pass_ms += args.slow_ms  # as its timing at load would have said

    def slow_run(*a, **k):
        time.sleep(args.slow_ms / 1000.0)
        return _run(*a, **k)

    _session.run = slow_run
_paste = face_swapper.paste_swapped_face


def recording_paste(temp_frame, bgr_fake, M, target_face, *a, **k):
    pastes[read_stamp(temp_frame)] = (np.array(M, np.float64), int(bgr_fake.shape[0]))
    return _paste(temp_frame, bgr_fake, M, target_face, *a, **k)


face_swapper.paste_swapped_face = recording_paste

spent = {}  # stage -> [seconds]


def timed(name, fn):
    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            spent.setdefault(name, []).append(time.perf_counter() - t)
    return wrapper


looked = set()  # frame indexes the detector ran on
_detect = ui.detect_one_face_fast


def recording_detect(frame, *a, **k):
    looked.add(read_stamp(frame))
    time.sleep(args.slow_look_ms / 1000.0)
    return _detect(frame, *a, **k)


ui.detect_one_face_fast = timed("detect", recording_detect)
for pair in args.set:
    name, value = pair.split("=", 1)
    setattr(ui, name, type(getattr(ui, name))(value))
face_swapper.swap_face = timed("swap+paste", face_swapper.swap_face)
face_swapper.AsyncLiveSwapper.swap = timed("async paste", face_swapper.AsyncLiveSwapper.swap)
face_swapper._swap_aligned_face = timed("async model", face_swapper._swap_aligned_face)

shown = []  # (frame index, time shown, face crop)


def recording_tick(self):
    if self._stop_event.is_set():
        self.close()
        return
    try:
        frame = self._processed_queue.get_nowait()
    except Exception:
        return
    shown.append((read_stamp(frame), time.perf_counter(), frame[ry0:ry1, rx0:rx1].copy()))
    # the display work the app does on this thread
    ui._bgr_to_qpixmap(ui.fit_image_to_size(frame, self.width(), self.height()))


app = QApplication.instance() or QApplication([])
ui.VideoCapturer = ReplayCapture
ui.WebcamPreviewWindow._tick = recording_tick
statuses = []
ui.update_status = lambda text, *a, **k: statuses.append(str(text))
face_swapper.update_status = lambda text, *a, **k: statuses.append(str(text))

window = ui.WebcamPreviewWindow(0)
window.show()
QTimer.singleShot(int((args.seconds + 0.6) * 1000), app.quit)
run_start = time.perf_counter()
app.exec()
window.close()
run_s = time.perf_counter() - run_start
face_swapper.paste_swapped_face = _paste

# ── numbers ─────────────────────────────────────────────────────────────
warm = int(args.fps)  # the first second is start-up
rows = [(i, t, crop) for i, t, crop in shown if warm <= i < N]
idx = [i for i, _, _ in rows]
distinct = sorted(set(idx))
span = (rows[-1][1] - rows[0][1]) if len(rows) > 1 else 1.0
delay_ms = [1000 * (t - read_at[i]) for i, t, _ in rows if i in read_at]

errs, offs, err_looked, err_carried = [], [], [], []
each = {}  # frame number -> how far off its swap was drawn
for i in distinct:
    if i not in pastes:
        continue
    M, size = pastes[i]
    used = template_in_frame(M, size)
    true = truth_template(truth[i], 128)
    errs.append(float(np.mean(np.linalg.norm(used - true, axis=1))))
    each[i] = round(errs[-1], 1)
    (err_looked if i in looked else err_carried).append(errs[-1])
    offs.append((used - true).mean(axis=0))
errs = np.asarray(errs) if errs else np.zeros(1)
offs = np.asarray(offs) if offs else np.zeros((1, 2))
# wobble: how much the face-centre offset changes from one shown frame to the next
wobble = np.linalg.norm(np.diff(offs, axis=0), axis=1) if len(offs) > 1 else np.zeros(1)


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else 0.0


result = {
    "label": args.label, "case": args.case, "repo": args.repo,
    "async": modules.globals.live_async_swap, "mask": bool(modules.globals.occlusion_mask),
    "notes": notes, "load_s": round(load_s, 1),
    "camera_fps": args.fps,
    "shown_fps": round((len(distinct) - 1) / span, 2) if len(distinct) > 1 else 0.0,
    "delay_ms_mean": round(float(np.mean(delay_ms)), 1) if delay_ms else None,
    "delay_ms_p95": round(pct(delay_ms, 95), 1) if delay_ms else None,
    "swapped_share": round(sum(1 for i in distinct if i in pastes) / max(1, len(distinct)), 4),
    "iod_px": round(iod_px, 1),
    "offset_px_mean": round(float(errs.mean()), 2),
    "offset_px_p95": round(pct(errs, 95), 2),
    "offset_px_max": round(float(errs.max()), 2),
    "offset_pct_iod_mean": round(100 * float(errs.mean()) / iod_px, 2),
    "looked_share": round(len(err_looked) / max(1, len(err_looked) + len(err_carried)), 3),
    "offset_px_looked": round(float(np.mean(err_looked)), 2) if err_looked else None,
    "offset_px_carried": round(float(np.mean(err_carried)), 2) if err_carried else None,
    "offset_px_carried_max": round(float(np.max(err_carried)), 2) if err_carried else None,
    "wobble_px_mean": round(float(wobble.mean()), 2),
    "wobble_px_p95": round(pct(wobble, 95), 2),
    "stage_ms": {k: [round(1000 * float(np.mean(v[5:] or v)), 1), len(v)] for k, v in spent.items()},
    "statuses": statuses[-6:],
    "offset_px_by_frame": each,
}

if args.case == "still" and len(rows) > 5:
    stack = np.stack([c for _, _, c in rows]).astype(np.float32)
    inp = np.stack([frames[i][ry0:ry1, rx0:rx1] for i in idx]).astype(np.float32)
    inner = (slice(None), slice(int(0.25 * stack.shape[1]), int(0.8 * stack.shape[1])),
             slice(int(0.25 * stack.shape[2]), int(0.75 * stack.shape[2])))
    result["flicker_out"] = round(float(stack[inner].std(axis=0).mean()), 3)
    result["flicker_in"] = round(float(inp[inner].std(axis=0).mean()), 3)

# likeness and sharpness on a few shown frames (the full frame is rebuilt from the crop)
sims, sharp = [], []
for i, _, crop in rows[::max(1, len(rows) // 12)]:
    full = frames[i].copy()
    full[ry0:ry1, rx0:rx1] = crop
    face = face_analyser.get_one_face(full)
    if face is not None and getattr(face, "normed_embedding", None) is not None:
        sims.append(float(np.dot(face.normed_embedding, source_face.normed_embedding)))
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hh, ww = g.shape
    sharp.append(float(cv2.Laplacian(g[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4], cv2.CV_32F).var()))
result["likeness_mean"] = round(float(np.mean(sims)), 4) if sims else None
result["sharpness_mean"] = round(float(np.mean(sharp)), 1) if sharp else None
result["frames_shown"] = len(rows)
result["run_s"] = round(run_s, 1)

if args.dump:
    os.makedirs(args.dump, exist_ok=True)
    for n, (i, _, crop) in enumerate(rows[::max(1, len(rows) // 6)][:6]):
        cv2.imwrite(os.path.join(args.dump, f"{args.label or args.case}_{n}_f{i}.jpg"), crop)
    vw = cv2.VideoWriter(os.path.join(args.dump, f"{args.label or args.case}.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (rx1 - rx0, ry1 - ry0))
    last = 0
    for k, (i, t, crop) in enumerate(rows):  # hold each frame for as long as it was on screen
        until = rows[k + 1][1] if k + 1 < len(rows) else t + 1 / args.fps
        n = max(1, round((until - rows[0][1]) * args.fps) - last)
        last += n
        for _ in range(n):
            vw.write(crop)
    vw.release()

print(json.dumps(result, indent=1))
if args.out:
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
