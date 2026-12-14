from typing import Any, List, Optional, Tuple
import cv2
import functools
import insightface
import logging
import queue
import threading
import numpy as np
import platform
import modules.globals
import modules.processors.frame.core
from insightface.utils import face_align
from modules import imread_unicode, imwrite_unicode, licence
from modules.core import update_status
from modules.face_analyser import get_one_face, get_many_faces, default_source_face, get_source_face
from modules.typing import Face, Frame
from modules.utilities import (
    is_image,
    is_video,
)
from modules.cluster_analysis import find_closest_centroid
from modules.gpu_processing import gpu_gaussian_blur, gpu_sharpen, gpu_add_weighted, gpu_resize
from modules.platform_info import OPENVINO_PROVIDER_CONFIG
import glob
import hashlib
import os
import shutil
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import sys
import time

FACE_SWAPPER = None
_LOADED_FOR = None  # the model FACE_SWAPPER is (_loaded_as): a fallback to inswapper_128 counts as that
THREAD_LOCK = threading.Lock()
NAME = "DLC.FACE-SWAPPER"

# --- START: Added for Interpolation ---
PREVIOUS_FRAME_RESULT = None # Stores the final processed frame from the previous step
# --- END: Added for Interpolation ---

# --- Poisson blend (ported from deep-live-cam-gumroad-edition) ---
# Root-cause fix for the "wobble": the blend mask is NOT built from the
# independently-detected 106-pt landmarks (they jitter sub-pixel every frame
# and seamlessClone is hyper-sensitive to its mask boundary). Instead it is
# derived from the swap's OWN affine transform (M) + the swapped pixels
# (bgr_fake), so the mask is locked exactly to where the swapped face was
# placed — no independent jitter source, no EMA, no lag. The mask is cached
# when the face is nearly still so an identical array is reused (zero wobble).
_ELLIPTICAL_MASK_CACHE: dict = {}
_poisson_cached_mask: Optional[np.ndarray] = None
_poisson_cached_key: Optional[tuple] = None


def _create_elliptical_mask(size: Tuple[int, int]) -> np.ndarray:
    """Fixed, heavily-blurred elliptical mask in aligned-face space.

    Geometry-based (not content-adaptive) and cached by size — identical
    every frame for the same model input size, so it contributes no jitter.
    """
    global _ELLIPTICAL_MASK_CACHE
    if size in _ELLIPTICAL_MASK_CACHE:
        return _ELLIPTICAL_MASK_CACHE[size]
    h, w = size
    center = (w // 2, h // 2)
    axes = (int(w * 0.44), int(h * 0.44))
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    if h * w < 65536:
        mask = cv2.GaussianBlur(mask, (31, 31), 12)
    else:
        mask = gpu_gaussian_blur(mask, (31, 31), 12)
    _ELLIPTICAL_MASK_CACHE[size] = mask
    return mask


def _apply_poisson_blend(swapped_frame: Frame, original_frame: Frame,
                         target_face: Face, affine_matrix: np.ndarray = None,
                         bgr_fake: np.ndarray = None) -> Frame:
    """Poisson-blend the swapped face onto the original frame.

    Preferred path derives the blend mask from the swap's inverse affine so
    it tracks the swapped face exactly per-frame (no landmark jitter, no
    smoothing). Falls back to a cached bbox-ellipse if the affine is absent.
    Writes only the blended ellipse back so other faces are preserved.
    """
    global _poisson_cached_mask, _poisson_cached_key
    try:
        # ---- Preferred: blend ONLY the genuinely-swapped region ----
        # Use the exact paste-back mask (warped elliptical mask), eroded so
        # the Poisson seam sits on solidly-swapped pixels only.
        if affine_matrix is not None and bgr_fake is not None:
            try:
                h, w = swapped_frame.shape[:2]
                fh, fw = bgr_fake.shape[:2]
                inv = cv2.invertAffineTransform(affine_matrix)
                corners = np.array([[0, 0, 1], [fw, 0, 1], [fw, fh, 1], [0, fh, 1]],
                                   dtype=np.float32)
                t = corners @ inv.T
                px1 = max(0, int(np.floor(t[:, 0].min())))
                py1 = max(0, int(np.floor(t[:, 1].min())))
                px2 = min(w, int(np.ceil(t[:, 0].max())))
                py2 = min(h, int(np.ceil(t[:, 1].max())))
                rw, rh = px2 - px1, py2 - py1
                if rw > 8 and rh > 8:
                    roi_aff = inv.copy()
                    roi_aff[0, 2] -= px1
                    roi_aff[1, 2] -= py1
                    fm = _create_elliptical_mask((fh, fw))
                    mroi = cv2.warpAffine(fm, roi_aff, (rw, rh),
                                          flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    bin_roi = np.where(mroi > 0.5, np.uint8(255), np.uint8(0))
                    k = max(3, (min(rw, rh) // 20) | 1)
                    bin_roi = cv2.erode(bin_roi,
                                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                    bx, by, bw, bh = cv2.boundingRect(bin_roi)
                    if bw > 0 and bh > 0:
                        mx1, my1 = px1 + bx, py1 + by
                        mx2, my2 = mx1 + bw - 1, my1 + bh - 1
                        # seamlessClone needs the cloned region off the border
                        if mx1 > 0 and my1 > 0 and mx2 < w - 1 and my2 < h - 1:
                            mask = np.zeros((h, w), dtype=np.uint8)
                            mask[py1:py2, px1:px2] = bin_roi
                            center = (mx1 + bw // 2, my1 + bh // 2)
                            blended = cv2.seamlessClone(swapped_frame, original_frame,
                                                        mask, center, cv2.NORMAL_CLONE)
                            np.copyto(swapped_frame[my1:my2 + 1, mx1:mx2 + 1],
                                      blended[my1:my2 + 1, mx1:mx2 + 1],
                                      where=mask[my1:my2 + 1, mx1:mx2 + 1, None].astype(bool))
                            return swapped_frame
            except Exception:
                pass  # fall through to the robust bbox-ellipse path below
        # ---- Fallback: bbox-ellipse (defensive, cached when still) ----
        if not hasattr(target_face, 'bbox') or target_face.bbox is None:
            return swapped_frame
        x1, y1, x2, y2 = target_face.bbox.astype(int)
        h, w = swapped_frame.shape[:2]
        x1, y1 = (max(0, x1), max(0, y1))
        x2, y2 = (min(w, x2), min(h, y2))
        if x2 <= x1 or y2 <= y1 or x2 - x1 <= 10 or (y2 - y1 <= 10):
            return swapped_frame
        padding = int(min(x2 - x1, y2 - y1) * 0.1)
        x1_p = max(0, x1 - padding)
        y1_p = max(0, y1 - padding)
        x2_p = min(w, x2 + padding)
        y2_p = min(h, y2 + padding)
        center_x = int(round((x1 + x2) / 2.0))
        center_y = int(round((y1 + y2) / 2.0))
        radius_x = max(1, int(round((x2_p - x1_p) / 2.0)))
        radius_y = max(1, int(round((y2_p - y1_p) / 2.0)))
        if not (0 <= center_x < w and 0 <= center_y < h):
            return swapped_frame
        center = (center_x, center_y)
        if center_x - radius_x < 0 or center_x + radius_x >= w or center_y - radius_y < 0 or (center_y + radius_y >= h):
            return swapped_frame
        # Reuse cached mask when center/radius unchanged frame-to-frame
        # (face nearly still) — saves the np.zeros + cv2.ellipse, and the
        # identical array means literally zero wobble while still.
        mask_key = (center_x, center_y, radius_x, radius_y, h, w)
        if _poisson_cached_key == mask_key and _poisson_cached_mask is not None:
            mask = _poisson_cached_mask
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, center, (radius_x, radius_y), 0, 0, 360, 255, -1)
            if np.sum(mask) == 0:
                return swapped_frame
            _poisson_cached_mask = mask
            _poisson_cached_key = mask_key
        blended = cv2.seamlessClone(swapped_frame, original_frame, mask, center, cv2.NORMAL_CLONE)
        # Composite ONLY this face's ellipse back (ROI-bounded) so previously
        # blended faces in multi-face mode are preserved.
        rx0 = max(0, center_x - radius_x)
        rx1 = min(w, center_x + radius_x + 1)
        ry0 = max(0, center_y - radius_y)
        ry1 = min(h, center_y + radius_y + 1)
        roi_mask = mask[ry0:ry1, rx0:rx1]
        np.copyto(swapped_frame[ry0:ry1, rx0:rx1],
                  blended[ry0:ry1, rx0:rx1],
                  where=roi_mask[:, :, None].astype(bool))
        return swapped_frame
    except Exception:
        return swapped_frame

# --- START: Mac M1-M5 Optimizations ---
IS_APPLE_SILICON = platform.system() == 'Darwin' and platform.machine() == 'arm64'
FRAME_CACHE = deque(maxlen=3)  # Cache for frame reuse
FACE_DETECTION_CACHE = {}  # Cache face detections
LAST_DETECTION_TIME = 0
DETECTION_INTERVAL = 0.033  # ~30 FPS detection rate for live mode
FRAME_SKIP_COUNTER = 0
ADAPTIVE_QUALITY = True
# --- END: Mac M1-M5 Optimizations ---

abs_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(abs_dir))), "models"
)

def pre_check() -> bool:
    # Use models_dir instead of abs_dir to save to the correct location
    download_directory_path = models_dir

    # Make sure the models directory exists, catch permission errors if they occur
    try:
        os.makedirs(download_directory_path, exist_ok=True)
    except OSError as e:
        logging.error(f"Failed to create directory {download_directory_path} due to permission error: {e}")
        return False

    from modules.model_downloader import ensure_any

    variants = ["inswapper_128.onnx", "inswapper_128_fp16.onnx"]
    if _HAS_TORCH_CUDA:
        variants.reverse()
    if ensure_any(variants) is None:
        update_status(
            "Could not obtain the inswapper model. Place inswapper_128.onnx in "
            "the models folder manually or check your internet connection.",
            NAME,
        )
        return False

    from modules import model_downloader

    # The face detection models. Live and every photo or video need them, so
    # they come now, before the window opens, not on the first click on Live.
    if not model_downloader.ensure_insightface_pack("buffalo_l"):
        update_status(
            "Could not download the face detection models (buffalo_l, about 340 MB). "
            "Check your internet connection and start again.",
            NAME,
        )
        return False

    # Occlusion mask models. Optional: a failed download only costs the mask.
    for name in OCCLUDER_NAMES or OCCLUDER_AUTO:
        target = os.path.join(models_dir, f"{name}.onnx")
        complete = os.path.isfile(target) and os.path.getsize(target) == OCCLUDER_SIZES[name]
        if not complete and not model_downloader._download(
            f"{name}.onnx", OCCLUDER_URLS[name], target, OCCLUDER_SIZES[name]
        ):
            update_status(
                f"Could not download {name}.onnx; the occlusion mask stays off "
                "until it is in the models folder.",
                NAME,
            )
    name = _wanted_model() or SWAPPER_AUTO
    if name in SWAPPER_256 and not _ensure_swapper_256(name):
        update_status(f"Could not download {name}.onnx; using inswapper_128.", NAME)
    return True


def _ensure_swapper_256(name: str) -> bool:
    """Downloads a 256-px swap model unless it is complete in the models folder."""
    from modules import model_downloader
    release, size, _ = SWAPPER_256[name]
    target = os.path.join(models_dir, f"{name}.onnx")
    with model_downloader._lock_for(target):  # two switches to one model: one download
        if os.path.isfile(target) and os.path.getsize(target) == size:
            return True
        return model_downloader._download(f"{name}.onnx", _FACEFUSION_RELEASES + f"{release}/{name}.onnx", target, size)


def _wanted_model() -> str:
    """The model picked under Swap model, else DLC_SWAPPER; "" = choose automatically."""
    choice = getattr(modules.globals, "swap_model", "auto")
    return choice if choice in SWAP_MODEL_CHOICES and choice != "auto" else SWAPPER_NAME



def pre_start() -> bool:
    # Check for either model variant
    fp16_path = os.path.join(models_dir, "inswapper_128_fp16.onnx")
    fp32_path = os.path.join(models_dir, "inswapper_128.onnx")
    if not os.path.exists(fp16_path) and not os.path.exists(fp32_path):
        update_status(f"Model not found in {models_dir}. Please download inswapper_128.onnx.", NAME)
        return False

    # Try to get the face swapper to ensure it loads correctly
    if get_face_swapper() is None:
        # Error message already printed within get_face_swapper
        return False

    return True


def get_face_swapper() -> Any:
    global FACE_SWAPPER, _LOADED_FOR
    if FACE_SWAPPER is not None:  # no lock: a model switch loading meanwhile must not stall frames
        return FACE_SWAPPER
    # Nothing is said while THREAD_LOCK is held: on the UI thread update_status
    # runs the event loop, and anything that then wants the swapper again
    # waits on this lock forever. Messages are collected and shown after it.
    said = []
    update_status("Loading the face swap model...", NAME)
    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            wanted = _wanted_model()
            FACE_SWAPPER = _load_face_swapper(said, wanted)
            _LOADED_FOR = _loaded_as(FACE_SWAPPER)
    for text in said:
        update_status(text, NAME)
    return FACE_SWAPPER


def _loaded_as(model: Any) -> str:
    """The Swap model name of a loaded model: a 256-px one that could not be
    used fell back to inswapper_128, so picking it again tries it again."""
    return model.name if isinstance(model, _Swapper256) else "inswapper_128"


def switch_face_swapper() -> None:
    """Puts the model now chosen under Swap model in place of the running one,
    which keeps swapping until the new one is ready. Run it off the UI thread."""
    global FACE_SWAPPER, _LOADED_FOR
    name = _wanted_model() or SWAPPER_AUTO
    busy = getattr(sys.modules.get("modules.ui"), "_WEBCAM_PREVIEW", None) is not None  # Live is on
    # Outside the lock: a first use downloads 400 to 560 MB.
    if name in SWAPPER_256 and not _ensure_swapper_256(name):
        update_status(f"Could not download {name}.onnx; the current swap model stays on.", NAME)
        return
    said = []
    # _cuda_graph_lock: loading inswapper re-records the CUDA graph the running
    # inswapper replays from; frames wait for it instead of reading it half-made.
    with THREAD_LOCK, _cuda_graph_lock:
        wanted = _wanted_model()
        if (wanted or SWAPPER_AUTO) != name:
            return  # picked again since: that pick's own job downloads and loads it
        if FACE_SWAPPER is None or _LOADED_FOR != name:  # an earlier switch may have loaded it
            new = _load_face_swapper(said, wanted)
            if new is not None:
                # Timed while Live keeps the same hardware busy: its time decides
                # for this run and is not kept (_timed_idle). The next start times it idle.
                new.dlc_timed_busy = busy
                FACE_SWAPPER, _LOADED_FOR = new, _loaded_as(new)
        elif STATUS_NOTES.get("swap"):  # e.g. Auto <-> inswapper_128: already running
            said.append(STATUS_NOTES["swap"])
    for text in said:
        update_status(text, NAME)


def _load_face_swapper(said: list, choice: str) -> Any:
    """Loads the swap model, or returns None. Called with THREAD_LOCK held."""
    # Prefer FP16 on GPUs with Tensor Cores (Turing+) — half the
    # memory bandwidth, faster inference.  Fall back to FP32 for
    # older GPUs (e.g. GTX 16xx) where FP16 can produce NaN.
    fp32_path = os.path.join(models_dir, "inswapper_128.onnx")
    fp16_path = os.path.join(models_dir, "inswapper_128_fp16.onnx")
    use_fp16 = _HAS_TORCH_CUDA and os.path.exists(fp16_path)
    if use_fp16:
        model_path = fp16_path
    elif os.path.exists(fp32_path):
        model_path = fp32_path
    else:
        if not pre_check():
            return None
        model_path = fp16_path if os.path.exists(fp16_path) else fp32_path
        if not os.path.exists(model_path):
            said.append(f"No inswapper model found in {models_dir}.")
            return None
    # On Apple Silicon, rewrite Pad(reflect) → Slice+Concat so
    # CoreML can run the entire model in a single partition on
    # the Neural Engine instead of bouncing between CPU and ANE.
    if IS_APPLE_SILICON:
        from modules.onnx_optimize import optimize_for_coreml
        model_path = optimize_for_coreml(model_path)

    print(f"[{NAME}] Loading face swapper model from: {model_path}")
    try:
        providers_config = []
        for p in modules.globals.execution_providers:
            if p == "CoreMLExecutionProvider" and IS_APPLE_SILICON:
                # Enhanced CoreML configuration for M1-M5
                providers_config.append((
                    "CoreMLExecutionProvider",
                    {
                        "ModelFormat": "MLProgram",
                        "MLComputeUnits": "ALL",  # Use Neural Engine + GPU + CPU
                        "SpecializationStrategy": "FastPrediction",
                        "AllowLowPrecisionAccumulationOnGPU": 1,
                        "EnableOnSubgraphs": 1,
                    }
                ))
            elif p == "CUDAExecutionProvider":
                # Use bare provider — ONNX Runtime defaults are
                # fastest on modern GPUs (Blackwell/sm_120).
                providers_config.append(p)
            elif p == "OpenVINOExecutionProvider":
                providers_config.append(OPENVINO_PROVIDER_CONFIG)
            else:
                providers_config.append(p)
        swapper = insightface.model_zoo.get_model(
            model_path,
            providers=providers_config,
        )
        # Set up CUDA graph session for faster inference
        if _HAS_TORCH_CUDA and any(
            p == "CUDAExecutionProvider" or
            (isinstance(p, tuple) and p[0] == "CUDAExecutionProvider")
            for p in providers_config
        ):
            _init_cuda_graph_session(model_path, swapper)
        # ONNX Runtime quietly falls back to the CPU when the asked-for
        # backend cannot start (e.g. CUDA libraries missing): say so.
        session = getattr(swapper, "session", None)
        active = session.get_providers() if hasattr(session, "get_providers") else []
        wanted = [p for p in modules.globals.execution_providers if p != "CPUExecutionProvider"]
        if active and wanted and set(active) <= {"CPUExecutionProvider"}:
            said.append(
                f"{wanted[0]} did not start, so the face swap runs on the CPU and will be slow "
                "(normal on a PC without a supported graphics card; otherwise see "
                "'Too slow' in the README).")
        else:
            said.append("Face swapper model loaded successfully"
                        + (f" ({active[0]})." if active else "."))
    except Exception as e:
        said.append(f"Error loading face swapper model: {e}")
        return None
    # ponytail: inswapper always loads first as the fallback, even when another
    # model is chosen; load only that one if start time matters.
    chosen, note = _prefer_256(swapper, choice)
    said.append(note)
    STATUS_NOTES["swap"] = note
    if chosen is not swapper:  # free inswapper's CUDA graph copy
        _cuda_graph_session.update(session=None, io_binding=None, ort_input=None,
                                   ort_latent=None, recorded=False)
    return chosen


class _Swapper256:
    """A 256-px FaceFusion swap model behind INSwapper's get() interface."""

    input_size = (256, 256)

    def __init__(self, name: str, session: Any):
        self.name, self.session = name, session
        self.hyper = name.startswith("hyperswap")

    def swap_aligned(self, source_face: Face, aimg: np.ndarray) -> np.ndarray:
        # As FaceFusion feeds them: RGB; HyperSwap in [-1, 1] with the
        # normalised embedding, AlphaFace in [0, 1] with the raw one.
        x = aimg[:, :, ::-1].astype(np.float32) / 255.0
        if self.hyper:
            x = x * 2.0 - 1.0
        embedding = source_face.normed_embedding if self.hyper else source_face.embedding
        out = self.session.run(["output"], {
            "source": embedding.reshape(1, -1).astype(np.float32),
            "target": np.ascontiguousarray(x.transpose(2, 0, 1)[None]),
        })[0][0].transpose(1, 2, 0)
        if self.hyper:
            out = out * 0.5 + 0.5
        return np.ascontiguousarray((out.clip(0, 1)[:, :, ::-1] * 255).round().astype(np.uint8))

    def get(self, img: Frame, target_face: Face, source_face: Face, paste_back: bool = False):
        aimg, M = face_align.norm_crop2(img, target_face.kps, self.input_size[0])
        return self.swap_aligned(source_face, aimg), M


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _session_pass_ms(session: Any, runs: int = 6) -> float:
    """Best time of one pass on dummy inputs of the model's own shapes (2 warm-up passes)."""
    feed = {
        i.name: np.random.rand(*[d if isinstance(d, int) else 1 for d in i.shape]).astype(
            np.float16 if "float16" in i.type else np.float32)
        for i in session.get_inputs()
    }
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - start)
    return min(times[2:]) * 1000.0


def _load_swapper_256(name: str) -> Any:
    import onnxruntime
    from modules.processors.frame._onnx_enhancer import build_provider_config

    model_path = os.path.join(models_dir, f"{name}.onnx")
    if not os.path.isfile(model_path):
        return None  # pre_check or switch_face_swapper already said the download failed
    if _sha256(model_path) != SWAPPER_256[name][2]:
        raise ValueError(f"{name}.onnx is not the file this app was tested with. "
                         "Delete it from the models folder and restart to download it again")
    providers = [
        # The Neural Engine runs HyperSwap about 5x slower than the GPU
        # (167 vs 33 ms per pass on an M2 Max), so keep CoreML on the GPU.
        (p[0], {**p[1], "MLComputeUnits": "CPUAndGPU"})
        if isinstance(p, tuple) and p[0] == "CoreMLExecutionProvider" else p
        for p in build_provider_config()
    ]
    return _Swapper256(name, onnxruntime.InferenceSession(model_path, providers=providers))


def _prefer_256(inswapper: Any, wanted: str) -> tuple:
    """(model, status line): the 256-px model ``wanted`` (a _wanted_model()
    value) names, else inswapper_128."""
    name = wanted or SWAPPER_AUTO
    if name not in SWAPPER_256:
        return inswapper, _inswapper_note(inswapper)
    try:
        candidate = _load_swapper_256(name)
        if candidate is None:
            return inswapper, _inswapper_note(inswapper, f"; {name}.onnx could not be downloaded")
        ms = candidate.dlc_pass_ms = _session_pass_ms(candidate.session)  # also decides Smooth mode
        where = candidate.session.get_providers()[0]
        return candidate, f"Face swap model: {name} on {where} ({ms:.0f} ms per pass)."
    except Exception as e:
        return inswapper, _inswapper_note(inswapper, f"; {name} not used: {e}")


def _inswapper_note(inswapper: Any, why: str = "") -> str:
    """The status line for inswapper_128: where it runs and one pass's time,
    measured here once (``dlc_pass_ms``), which decides the boost (_boost)."""
    session = getattr(inswapper.session, "_underlying", inswapper.session)  # what _swap_tiles runs
    where = session.get_providers()[0]
    # ponytail: a CPU is not timed (about 750 ms a pass, far over FILE_BOOST_PASS_MS);
    # a desktop CPU fast enough for the boost can still have it with DLC_SWAP_BOOST=1.
    if where != "CPUExecutionProvider" and SWAP_BOOST not in ("0", "1"):
        try:
            with modules.globals.dml_lock:  # DirectML runs one model at a time; free elsewhere
                inswapper.dlc_pass_ms = _session_pass_ms(session)
            why = f"; {inswapper.dlc_pass_ms:.0f} ms per pass" + why
        except Exception as e:  # never cost the swap itself
            why += f"; not timed, so faces stay at 128 px: {e}"
    return f"Face swap model: inswapper_128 on {where}" + (f" ({why[2:]})." if why else ".")


_HAS_TORCH_CUDA = False
try:
    import torch
    if torch.cuda.is_available():
        _HAS_TORCH_CUDA = True
except ImportError:
    pass

# One template per size: with the boost, 128- and 256-px faces mix in one
# video, and a single shared slot let one render thread swap it under another.
@functools.lru_cache(maxsize=4)
def _get_soft_alpha(size: int) -> np.ndarray:
    """Feathered alpha template in aligned-face space, cached.

    The legacy paste-back eroded and Gaussian-blurred the warped mask in
    output coordinates with kernels scaled to the output face size, which
    made the per-frame cost quartic in face linear size. Doing the same
    erode+blur once in aligned space and then warping the *soft* mask
    per-frame gives a visually equivalent feather at O(crop_area) cost —
    the feather radius scales naturally with the affine transform.
    """
    # Elliptical (not square) template — matches the gumroad edition's
    # _create_elliptical_mask. A full/eroded square leaves the aligned
    # crop's corners near-opaque, so the swapped square's straight edges
    # show as a visible box on the face. An ellipse (axes 0.44*size) zeroes
    # the corners and the heavy blur feathers smoothly into the original.
    center = (size // 2, size // 2)
    axes = (int(size * 0.44), int(size * 0.44))
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, ((31 * size // 128) | 1,) * 2, 12 * size / 128)
    mask.setflags(write=False)  # shared by every caller
    return mask  # uint8 [0, 255] — blended via cv2 SIMD ops


@functools.lru_cache(maxsize=4)
def _masked_alpha(size: int) -> np.ndarray:
    """The template used with the occlusion mask instead of the oval (uint8).

    The occluder already cuts the face out along its own contour, so from the
    eyes down this keeps the whole crop but a thin feathered border: jaw,
    cheeks and chin are swapped right up to the face's edge, where the oval
    left them half done. Above the eyes it keeps the oval's rounded top: there
    the occluder counts the hairline as face, and inswapper paints its own
    hair strokes at the temples. With the contour feather below, ArcFace
    likeness of the swap to the source rose by about 0.07 at every head angle
    in local tests (0.67 -> 0.74 on 37 faces turned 25 degrees or more).
    """
    scale = size / 128.0
    top = _get_soft_alpha(size).astype(np.float32) / 255.0
    top[size // 2:] = 1.0
    top = cv2.GaussianBlur(top, (0, 0), 2.0 * scale)  # no step at the eye line
    border = max(int(round(6 * scale)), 1)  # about FaceFusion's box mask at blur 0.15
    box = np.zeros((size, size), np.float32)
    box[border:-border, border:-border] = 1.0
    box = cv2.GaussianBlur(box, (0, 0), 2.25 * scale)  # 0 at the crop's edge: no seam there
    alpha = np.round(np.minimum(top, box) * 255.0).astype(np.uint8)
    alpha.setflags(write=False)  # shared by every caller
    return alpha


def _match_colour(fake: np.ndarray, original: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """``fake`` shifted so its median colour (LAB) where ``alpha`` pastes it
    (over half) is ``original``'s there; see COLOR_MATCH."""
    face = alpha > 127
    if np.count_nonzero(face) < 64:  # almost all covered: nothing to measure
        return fake
    fake_lab = cv2.cvtColor(fake, cv2.COLOR_BGR2LAB)
    shift = (np.median(cv2.cvtColor(original, cv2.COLOR_BGR2LAB)[face], axis=0)
             - np.median(fake_lab[face], axis=0))
    return cv2.cvtColor(np.clip(fake_lab + shift, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

# --- Occlusion mask ---
# The swap model repaints the whole aligned crop, so anything in front of the
# face (a hand, a cup, a microphone) gets a face painted over it. A
# segmentation model marks the crop pixels that are unoccluded face, and that
# mask gates the paste-back alpha, so occluders keep their original pixels.
# The models are FaceFusion's ONNX exports of DeepFaceLab XSeg occluders.
_FACEFUSION_RELEASES = "https://github.com/facefusion/facefusion-assets/releases/download/"
# Swap models that draw the face at 256 px instead of inswapper's 128, so eyes
# and skin stay sharp on close faces: name -> (release, bytes, SHA-256).
SWAPPER_256 = {
    "hyperswap_1a_256": ("models-3.3.0", 402742682, "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add"),
    "hyperswap_1b_256": ("models-3.3.0", 402742682, "5124031789c42f71b9558fb71954ef7aedb6da7ed9fac79293e23c61a792a73e"),
    "alphaface_256": ("models-3.9.0", 555624110, "efcca3ffa1c28b75a007f689b39f7d4716c02810e7fa72d892e175f0b058a2e2"),
}
# Default: inswapper_128, which testers preferred to HyperSwap's look; its
# 128-px softness is handled by the boost below. DLC_SWAPPER names one model instead.
SWAPPER_AUTO = "inswapper_128"
# What the Swap model menu offers. "auto" leaves it to DLC_SWAPPER, else the rule above.
SWAP_MODEL_CHOICES = ("auto", "inswapper_128", *SWAPPER_256)
SWAPPER_NAME = os.environ.get("DLC_SWAPPER", "").strip().lower()
if SWAPPER_NAME and SWAPPER_NAME not in SWAPPER_256 and SWAPPER_NAME != "inswapper_128":
    print(f"DLC_SWAPPER={SWAPPER_NAME} is not a known swap model; choosing automatically")
    SWAPPER_NAME = ""

OCCLUDER_URLS = {
    "xseg_1": _FACEFUSION_RELEASES + "models-3.1.0/xseg_1.onnx",
    "xseg_2": _FACEFUSION_RELEASES + "models-3.1.0/xseg_2.onnx",
    "xseg_3": _FACEFUSION_RELEASES + "models-3.2.0/xseg_3.onnx",
}
# Default ("auto"): xseg_2 alone, the cleanest single model on hands, thin
# objects and glasses in local tests. Where one pass is cheap enough (fast
# discrete GPUs) xseg_3 is added and a pixel counts as visible face only if
# both agree (per-pixel minimum): fewer leaks for one extra pass per frame.
# DLC_OCCLUDER overrides with a comma-separated list, e.g. "xseg_2,xseg_3".
# xseg_1 is the one that keeps hair across the face, but it drops lenses of
# glasses, so it is opt-in.
OCCLUDER_AUTO = ("xseg_2", "xseg_3")
OCCLUDER_AUTO_BUDGET_MS = 4.0
OCCLUDER_SIZES = {"xseg_1": 70324286, "xseg_2": 70324286, "xseg_3": 70327709}  # bytes
# Fingerprints of the files this was developed and tested with. Checked every
# time a model is loaded, so a swapped or damaged download is never used.
# ponytail: on Apple Silicon the file that runs is a rewrite of the checked one,
# cached beside it and not checked itself; rebuild it per start if that matters.
OCCLUDER_SHA256 = {
    "xseg_1": "c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3",
    "xseg_2": "cd9a0879eaf43841d765472cf1f8c330dbf9dcb03da0eace93e95f3bcc399042",
    "xseg_3": "48ccd7e8541e159a5a754ec9e62df2f12065f7df8f9af842c1750342c6533559",
}
OCCLUDER_NAMES = [
    name for name in dict.fromkeys(
        part.strip().lower() for part in os.environ.get("DLC_OCCLUDER", "").split(",")
    )
    if name in OCCLUDER_URLS
]
# Above this a pass costs more than a frame at 30 fps: say so in the status.
OCCLUDER_SLOW_MS = 30.0
OCCLUDER_SIZE = 256
# Feather sigmas in 128px aligned-face pixels, both inwards only: the occluder
# itself always stays fully original. Tight at every edge, so the face stays
# swapped right up to a finger or a glasses frame; a little wider along the
# face contour, where a hard cut shows as a seam. 5 there left a band of the
# original face inside the jaw and cheeks: 2 raised ArcFace likeness to the
# source by 0.06 to 0.07 on 42 test faces, with about as little of a hand or
# a microphone painted over (44 occluded faces).
OCCLUDER_EDGE_FEATHER = 1.5
OCCLUDER_CONTOUR_FEATHER = 2.0
# In the middle of the aligned face (eyes, nose, mouth) an edge that runs across
# the face is something in front of it, a hand lying under the eyes, not the
# face's own contour: the fade there is tighter still. With such a hand the two
# fades above gave 17% of the visible eye area back to the person's own eyes on
# a test frame; this gives 12% (5% for a hand held level). The face's own
# outline running down the face keeps the contour's fade (on a turned head the
# far cheek's outline passes through the middle as well); things thinner than
# the kernel that closes the contour, a finger or a pen, a fringe's lower edge,
# get the tight fade on every side.
OCCLUDER_MIDDLE_FEATHER = 0.75
# An island of "covered" that touches nothing outside the face and is smaller
# than this share of the crop is the model unsure about a mark or a highlight,
# not a hand or a cup, which reach in from the edge. Feathered, one on a
# forehead showed as a blotch of the person's own skin three times its size.
# Up to twice this size an island is closed in part, less the larger it is:
# cut off at one size, an island near it was closed in one frame and open in
# the next.
OCCLUDER_HOLE_MAX = 0.006
# Occluders thinner than this kernel (fingers, glasses frames) are closed over
# when finding the face contour, so they don't get the wide feather.
_OCCLUDER_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
_OCCLUDERS: Any = None  # onnxruntime sessions, or False once loading has failed
# The last load's status lines ("swap", "mask"). The models load before the
# window opens, so Live shows these again when it starts.
STATUS_NOTES: dict = {}
# A face inswapper draws at 128 px (no boost: Live on most hardware, small
# faces) is stretched over the face in the frame, which leaves the eyes soft.
# A light unsharp mask on the swapped crop brings the edges back and touches
# only pixels that are pasted, so a hand or glasses in front stay as they are.
# Strength; DLC_SWAP_SHARPEN=0 turns it off. 1.0 turned the model's dot pattern
# into coloured speckle on close faces; 0.5 keeps most of the crisper eyes.
try:
    SWAP_SHARPEN = min(float(os.environ.get("DLC_SWAP_SHARPEN", "0.5")), 5.0)  # "inf" would paint the face black
except ValueError:
    print("DLC_SWAP_SHARPEN is not a number (use 0 to turn it off); using 0.5")
    SWAP_SHARPEN = 0.5
# Pixel boost (FaceFusion's name; "swapper resolution" in VisoMaster and Rope).
# Where a face is drawn at least BOOST_MIN_SCALE x 128 px in the frame,
# inswapper runs on the 4 interleaved 128-px sub-grids of a 256-px crop and the
# outputs are put back together: a face drawn at 256 px instead of a stretched
# 128-px one, without the speckle. It costs 4 passes instead of 1, so it is used
# for photos and videos where one pass takes under FILE_BOOST_PASS_MS (a GPU or
# the Neural Engine, not a CPU), and in Live where it takes under
# LIVE_BOOST_PASS_MS (a fast graphics card), timed once at load. DLC_SWAP_BOOST=0
# never boosts; =1 boosts every face over the size, Live included. Live's
# single-face path with Async swap on never boosts (AsyncLiveSwapper: 128 px).
# ponytail: 256 only. 512 (16 passes) looked no better than 256 in local tests.
SWAP_BOOST = os.environ.get("DLC_SWAP_BOOST", "").strip()
BOOST_MIN_SCALE = 1.2  # boost faces drawn at least this much larger than 128 px
# No hysteresis needed: at 1.2x the 128- and 256-px swaps of a face differed by
# about as much as 0.5 px of landmark jitter does (4 test faces), so a face
# hovering there does not flicker between the two.
FILE_BOOST_PASS_MS = 100.0
LIVE_BOOST_PASS_MS = 4.0
# Set on Live's own thread (ui._ProcessingWorker): its swaps keep to Live's
# budget, while a render or the preview running beside it keeps to a file's.
LIVE_THREAD = threading.local()
# inswapper paints its own skin tone and light (from the source photo) over
# the face: an orange or blue cast. The swapped face is shifted to the median
# colour (LAB) of the face it covers, which took the colour gap from 4.0 to
# 0.8 (LAB units) on 33 test faces, likeness unchanged. DLC_COLOR_MATCH=0 turns it off.
COLOR_MATCH = os.environ.get("DLC_COLOR_MATCH", "1").strip() != "0"
# The mask needs only the frame and the alignment, so swap_face starts it here
# before the swap model runs and the paste collects it. Measured per frame:
# 40.4 -> 36.8 ms on an M2 Max (CoreML), 810 -> 753 ms on its CPU alone.
# Only on the backends it was run on. Elsewhere the paste computes the mask as
# before: DirectML runs one model at a time, and a second thread working beside
# the CUDA-graph swap is what fails with ORT CUDA 900 (see _run_swap_model).
# ponytail: add CUDA here once this has been run on an NVIDIA card.
_OCCLUSION_POOL = ThreadPoolExecutor(thread_name_prefix="occluder")
_MASK_BESIDE_SWAP = {"CoreMLExecutionProvider", "CPUExecutionProvider"}


def _kept(name: str, session: Any, decide: Any, keep: bool = True) -> bool:
    """A choice this app makes from a speed measured on this machine, made
    once and then kept (modules.globals.tuned, saved with the window's
    settings) until the settings are reset. Re-deciding at every start let a
    machine near a limit change its picture from one start to the next with
    no setting changed. Kept per hardware that really runs ``session``: a
    choice made while CUDA had not started must not outlive the driver fix."""
    try:
        where = getattr(session, "_underlying", session).get_providers()[0]
    except Exception:  # not a session (a test's stand-in): what was asked for
        where = ",".join(modules.globals.execution_providers)
    key = f"{name}@{where}"
    tuned = modules.globals.tuned
    if not isinstance(tuned.get(key), bool):
        if not keep:
            return bool(decide())  # for this run only: see _timed_idle
        tuned[key] = bool(decide())
    return tuned[key]


def _timed_idle(swapper: Any) -> bool:
    """False for a model that switch_face_swapper timed while Live kept the
    same hardware busy: what its time decides is used but not kept."""
    return getattr(swapper, "dlc_timed_busy", False) is not True


# Smooth mode on Automatic: Live runs the swap model off its loop
# (AsyncLiveSwapper) where one pass takes longer than this. With the face
# search, the mask and the paste that is under about 15 pictures a second,
# where a smooth picture with the face a moment behind beats a slideshow.
LIVE_SMOOTH_PASS_MS = 45.0


def live_needs_smooth() -> bool:
    """Whether the loaded swap model is too slow here to swap every Live frame
    in step, from its pass time measured at load: decided once per model and
    hardware (_kept). Frame times in Live itself are not used: a busy moment
    (a video call starting) would switch it on, and it would stay on."""
    swapper = FACE_SWAPPER
    if swapper is None:
        return False
    try:
        on_cpu = getattr(swapper.session, "_underlying", swapper.session).get_providers()[0] == "CPUExecutionProvider"
    except Exception:
        on_cpu = False
    pass_ms = getattr(swapper, "dlc_pass_ms", None)  # a CPU is not timed: slower by far
    if pass_ms is None and not on_cpu:
        return False  # not timed (DLC_SWAP_BOOST is set): nothing says it is slow
    name = getattr(swapper, "name", "inswapper_128")
    return _kept(f"smooth:{name}", swapper.session, lambda: on_cpu or pass_ms > LIVE_SMOOTH_PASS_MS,
                 _timed_idle(swapper))


def _load_occluder(name: str) -> Any:
    import onnxruntime
    from modules.onnx_optimize import optimize_for_coreml
    from modules.processors.frame._onnx_enhancer import build_provider_config

    model_path = os.path.join(models_dir, f"{name}.onnx")
    if not os.path.isfile(model_path):  # pre_check downloads it at startup
        raise FileNotFoundError(f"{name}.onnx is not in the models folder")
    if _sha256(model_path) != OCCLUDER_SHA256[name]:
        # ponytail: not deleted here (it may be the user's own file); they delete it, the next start fetches it.
        raise ValueError(f"{name}.onnx is not the file this app was tested with. "
                         "Delete it from the models folder and restart to download it again")
    # A fixed batch size plus the CoreML rewrites keep the whole graph in one
    # CoreML partition on Apple Silicon (a no-op elsewhere).
    model_path = optimize_for_coreml(
        model_path, input_shape=(1, OCCLUDER_SIZE, OCCLUDER_SIZE, 3)
    )
    providers = build_provider_config()
    # CoreML compiles a model at every start: 7 s for this one on an M2 Max,
    # 1.3 s from this folder (180 MB). ONNX Runtime finds a kept model by the
    # path of the file alone, so the folder is named after the file's size and
    # time and the ONNX Runtime version as well, and an older one is removed.
    # ponytail: the swap model is not kept (1 GB for 2 s), nor the face finder's.
    kept = os.path.join(models_dir, "coreml-cache")
    stat = os.stat(model_path)
    mine = os.path.join(kept, f"{name}-{stat.st_size:x}-{stat.st_mtime_ns:x}-{onnxruntime.__version__}")
    cached = [(p[0], {**p[1], "ModelCacheDirectory": mine}) if isinstance(p, tuple) and p[0] == "CoreMLExecutionProvider" else p
              for p in providers]
    if cached == providers:  # no CoreML here
        return onnxruntime.InferenceSession(model_path, providers=providers)
    for old in glob.glob(os.path.join(glob.escape(kept), f"{name}-*")):
        if old != mine:
            shutil.rmtree(old, ignore_errors=True)
    try:
        return onnxruntime.InferenceSession(model_path, providers=cached)
    except Exception:  # a folder cut off half-written, a full disk: compiled afresh as before
        shutil.rmtree(mine, ignore_errors=True)
        return onnxruntime.InferenceSession(model_path, providers=providers)


def _occluder_pass_ms(session: Any) -> float:
    """Fastest of a few passes on this machine, after warm-up."""
    blob = np.zeros((1, OCCLUDER_SIZE, OCCLUDER_SIZE, 3), dtype=np.float32)
    feed = {session.get_inputs()[0].name: blob}
    times = []
    for _ in range(8):
        start = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - start)
    return min(times[3:]) * 1000.0


def get_occluders() -> Any:
    global _OCCLUDERS
    if _OCCLUDERS is None:
        status = None
        with THREAD_LOCK:
            if _OCCLUDERS is None:
                try:
                    names = OCCLUDER_NAMES or list(OCCLUDER_AUTO[:1])
                    sessions = [_load_occluder(name) for name in names]
                    pass_ms = _occluder_pass_ms(sessions[0])
                    note = ""
                    if not OCCLUDER_NAMES and _kept("second_mask", sessions[0], lambda: pass_ms <= OCCLUDER_AUTO_BUDGET_MS):
                        try:
                            sessions.append(_load_occluder(OCCLUDER_AUTO[1]))
                            names.append(OCCLUDER_AUTO[1])
                        except Exception as e:  # the first model alone still gives a mask
                            note = f". {OCCLUDER_AUTO[1]} not added: {e}"
                    status = f"Occlusion mask: {' + '.join(names)} ({pass_ms:.1f} ms per pass){note}"
                    if pass_ms > OCCLUDER_SLOW_MS:
                        status += (". That is slow on this hardware: under More options, switch 'Keep "
                                   "hands and objects in front of the face' off for smoother live video")
                    _OCCLUDERS = sessions
                except Exception as e:
                    status = f"Occlusion mask unavailable: {e}"
                    _OCCLUDERS = False
                STATUS_NOTES["mask"] = status
        # Outside the lock: the UI's update_status pumps the event loop.
        if status:
            update_status(status, NAME)
    return _OCCLUDERS or None


def occlusion_mask_ready() -> bool:
    """True once the occluder models are loaded. Never triggers a load."""
    return bool(_OCCLUDERS)


@functools.lru_cache(maxsize=1)
def _face_middle() -> np.ndarray:
    """1 in the middle of the 128-px aligned face (eyes, nose, mouth: the same
    place for every face), fading to 0 before the cheeks, chin and hairline."""
    middle = np.zeros((128, 128), np.float32)
    cv2.ellipse(middle, (64, 60), (34, 36), 0, 0, 360, 1.0, -1)
    middle = cv2.GaussianBlur(middle, (0, 0), 3.0)
    middle.setflags(write=False)  # shared by every caller
    return middle


def _small_holes(face: np.ndarray) -> np.ndarray:
    """How far to close each pixel of ``face`` (bool: the model's mask cut at
    0.5): 1 in a small island of "covered" inside the face, less in a larger
    one, 0 everywhere else; see OCCLUDER_HOLE_MAX. Islands are joined across
    corners: a thin wire or a glasses rim running diagonally is one piece that
    reaches the outside, not a row of islands."""
    _count, labels, stats, _centres = cv2.connectedComponentsWithStats((~face).astype(np.uint8), connectivity=8)
    x, y, w, h, area = stats.T
    height, width = face.shape
    limit = max(OCCLUDER_HOLE_MAX * face.size, 1e-6)  # 0 switches the closing off
    close = np.clip(2.0 - area / limit, 0.0, 1.0).astype(np.float32)
    close[(x <= 0) | (y <= 0) | (x + w >= width) | (y + h >= height)] = 0.0  # it reaches in from outside
    close[0] = 0.0  # label 0 is the face itself
    return close[labels]


def occlusion_alpha(frame: Frame, M: np.ndarray, size: int) -> Optional[np.ndarray]:
    """Mask in aligned-face space (``size`` x ``size``, uint8): 255 where the
    face is visible, 0 where something covers it. None if unavailable.

    ``M`` is the affine that maps ``frame`` to the ``size`` x ``size`` crop.
    """
    occluders = get_occluders()
    if occluders is None:
        return None
    # Crop from the frame at the model's own resolution (M rescaled) instead
    # of resampling the caller's crop: sharper mask edges.
    crop = cv2.warpAffine(
        frame, M * (OCCLUDER_SIZE / size), (OCCLUDER_SIZE, OCCLUDER_SIZE),
        borderMode=cv2.BORDER_REPLICATE,
    )
    blob = crop[np.newaxis].astype(np.float32) / 255.0  # NHWC, BGR, [0, 1]
    mask = np.minimum.reduce([
        occluder.run(None, {occluder.get_inputs()[0].name: blob})[0][0, :, :, 0]
        for occluder in occluders
    ])
    # Feathering is done at 128px whatever the caller's crop size is.
    mask = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_AREA)
    close = _small_holes(mask > 0.5)
    if close.any():
        # Closed in the model's own soft mask, with the dip of the face around each one.
        close = np.maximum(close, cv2.dilate(close, np.ones((5, 5), np.uint8)) * (mask > 0.5))
        mask = mask + close * (1.0 - mask)

    def feather(m: np.ndarray, sigma: float, sideways: float = 0.0) -> np.ndarray:
        # Blur, then stretch [0.5, 1] to [0, 1]: the edge stays where the
        # model put it and the fade falls on the face side of it.
        return np.clip(cv2.GaussianBlur(m, (0, 0), sigmaX=sideways or sigma, sigmaY=sigma) * 2.0 - 1.0, 0.0, 1.0)

    contour = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _OCCLUDER_CLOSE_KERNEL)
    alpha = np.minimum(feather(mask, OCCLUDER_EDGE_FEATHER),
                       feather(contour, OCCLUDER_CONTOUR_FEATHER))
    middle = _face_middle()
    tight = np.minimum(feather(mask, OCCLUDER_MIDDLE_FEATHER),
                       feather(contour, OCCLUDER_MIDDLE_FEATHER, sideways=OCCLUDER_CONTOUR_FEATHER))
    alpha = middle * tight + (1.0 - middle) * alpha
    # Clipped: a model value a hair under 0 would round to -1, which as 8 bits is 255.
    alpha = np.rint(np.clip(np.minimum(mask, alpha), 0.0, 1.0) * 255.0).astype(np.uint8)
    if size != 128:
        alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_LINEAR)
    return alpha


# --- A hand in front of the face ---
# With a hand over part of the face the swap model draws the part still visible
# weakly: washed out and close to the person's own face, the more so the more
# is covered. The mask is not at fault there (it lets through 80 to 93% of the
# visible face): the model's own output for the visible part, before any paste,
# differs from its output for the uncovered face by 5 grey levels with a hand
# at the chin and by 15 to 22 with one up to the eyes (4 stock faces). The face
# finder also guesses the key points under the hand, a quarter of the distance
# between the eyes off with one eye covered, so the face is drawn out of place.
# Each face is therefore remembered as it last looked uncovered. While
# something covers it, the covered key points are put where that face had
# them, placed by the ones still visible, and the covered part of the swap
# model's input is taken from the remembered picture: the model is given a
# whole face. Only its input changes; what is in front of the face stays the
# camera's own picture, as before. What is covered is read from the mask of the
# frame before, carried to where the face is now, so the mask still runs beside
# the swap and no frame costs a second pass; the paste uses the frame's own.
# Measured in the finished picture, with a real hand laid over stock faces (16
# pictures: 8 moments of a clip, two source faces; the face remembered 0.4 s
# earlier) against the swap of the uncovered face with the hand on top: error
# on the visible face 5.5 -> 3.6 grey levels with the hand over the mouth, 7.5
# -> 3.0 over nose and mouth, 8.0 -> 3.6 up to the eyes, better in 16 of 16
# each; ArcFace closeness to that right picture 0.955 -> 0.973 and 0.886 ->
# 0.986. Key points under the hand: 10.8% -> 5.3% of the eye distance off (20
# covered faces). Live (tests/live_replay.py --case cover --cover-picture):
# drawn 6.1 -> 4.3 to 4.6 px from the true place, worst 5% 23 -> 12, pictures per
# second unchanged, the largest 5% of jumps between frames 3.6 -> 3.8 to 4.7 px;
# with the grey card 5.2 to 5.3 -> 5.0 to 5.2 px, those jumps 7.1 to 8.7 -> 9.5
# to 11.8. ArcFace likeness to the source photo is no measure here: the right
# picture itself scores 0.27 with one eye covered, a misplaced one 0.35.
# ponytail: a cut in a film from a covered face to another face in the same
# place gets one frame completed from the wrong face, and a person who takes
# another's place within WHOLE_KEEP_S and covers their mouth in the next few
# seconds is completed from the first; a single image, a face never seen
# uncovered and a cover over no key point are drawn as before. When one face
# is swapped twice in a frame (two mapped people both closest to it) the
# remembered picture is the swapped one. Two faces passing each other, or one
# half behind another from the start (the face finder then mostly reports
# one): the face in front can be completed for a frame from the other's
# picture, and a face never seen whole behind a larger one writes into that
# one's place (a frame number from swap_face would tell them apart, if it
# shows). In a file, WHOLE_KEEP_S and the fading of what a face showed at its
# best count the time the computer takes, not the film's: on a slow computer a
# face is forgotten after fewer frames (film time, the frame's number over the
# frame rate, if that ever shows).
# A face is covered when a key point is (no face showing around it) and the
# middle of the face (_face_middle) shows this much less than the remembered
# view did. Both, because either alone also happens with nothing in front of
# the face: a turned head, other light or a hand at the chin show less of the
# middle with every key point in the open (a tester's uncovered face read 0.89
# to 0.97 from frame to frame), and one key point can sit at the face's edge.
# By how much it shows, a face counted covered stays so until it is within
# half of this of its best again: something resting over a corner
# of the mouth read about this much less, and the face switched between
# completed and not up to 10 times a second. Only here: the same on TURNED
# kept a head that turned under such a cover completed, put by the wrong view.
# It costs: with key points noisy by 2.5 to 3%, a microphone over a corner of
# the mouth on a head turned about 20 degrees is completed from the front view
# for up to half a second at a time (14 to 18 frames, before: 2).
COVER_MISSING = 0.08
# How much less a view with every key point in the open may show and still
# replace the remembered one (a fresher picture of about as much). What the
# face showed at its best comes down by COVER_MISSING in WHOLE_KEEP_S of such
# views, so a face that reads lower for good (turned, in other light, another
# person in the same place) becomes the remembered one in a few seconds; with
# a key point covered it does not come down, however long the hand stays.
WHOLE_SLACK = 0.02
# A face seen for the first time is remembered from this share up.
WHOLE_FIRST = 0.8
# A remembered face not seen for this long is forgotten: someone else may sit there.
WHOLE_KEEP_S = 3.0
# How far a key point is in the open, and so the face finder's own: not at all
# where no more than the first share of the mask shows within SEEN_AROUND pixels
# of it (of the 128-px aligned face; the eyes are 35 apart), fully from the
# second share up.
# In between it is part the finder's, part the remembered face's: switched at
# one value, the face jumped as a hand's edge passed over a point. Cut at 0.65,
# 5x5 to 9x9 px gave the same result on 20 covered faces.
SEEN_AROUND = 3
SEEN_SHARES = (0.5, 0.8)
# How strongly the face is taken to be turned and sized as it last was with
# two key points in the open, against what the visible key points say: with
# one point showing they say nothing, with two or more nearly everything.
TURN_KEPT = 0.05
# A head turned far aside hides its far eye and its nose behind its own
# outline, which reads as covered too: from about 50 degrees, on a head
# modelled as a cylinder. So a face turned this far is not taken for covered:
# the nose's place between the eyes, off the middle, in eye distances (0
# facing the camera, 0.31 at 35 degrees, 0.45 at 45 on that model).
# With the eyes and the nose in the open, where they are is the face finder's
# and true. With one of them covered it is the finder's guess (until the face
# counts as covered) or placed (after), and a guess can land far to one side.
# So the head also has to have been on its way this far when its eyes and
# nose were last in the open: where the nose was then, moved on GOING frames
# at the pace of the frame before (at 7 pictures a second a quick turn goes
# from 35 degrees to past 50 in one frame; 1 or 2 frames let through turns of
# 240 degrees a second there, on the head model). A head that stood still
# facing the camera and is past 50 degrees one frame later is taken for covered.
ASIDE = 0.35
GOING = 3
# Key points are noisy (2 to 3% of the eye distance), and on a quick turn
# (about 100 degrees a second) the last two readings with the eyes and the nose
# in the open can stop just short of ASIDE and stay there while the head is
# held aside: the face was then completed from the earlier view for as long as
# it stayed turned (1 to 4 turns to 50 or 55 degrees in half a second in 40, on
# the head model). So the head counts as on its way this much nearer ASIDE when
# the frame looks like a turn: its far eye or its nose hidden and the near
# corner of the mouth in the open (a hand over the nose and mouth hides that
# corner too, and is completed as before). It costs a hand over the nose
# alone, or over the far eye and the nose, of a face already turned 20 to 35
# degrees, the nose guessed past ASIDE: more often drawn as before, not
# completed (a hand over the far eye alone is not affected).
ASIDE_TURNING = 0.08
# A remembered view serves the face turned about as it is in it. With the nose
# this much further to one side than there (about 12 degrees), a view with
# every key point in the open replaces the remembered one at once, however
# much of the face it shows; and nothing is completed from a view the face has
# turned away from since (by its eyes and nose when last in the open): less of
# it shows because it has turned, and its key points would be put where they
# were facing the other way (15 px off at 25 degrees, eyes 70 apart, on the
# head model). That view stays when something small covers a key point for
# good, a microphone at a corner of the mouth.
TURNED = 0.1
# ponytail: plain lists searched in full (a handful of faces at most). After a
# lasting cover of a key point (a scarf put on) the older picture stays the
# remembered one.
# Live's faces (True) apart from those of files and previews (False): a file
# can be saved, or a preview looked at, while Live runs, and its faces sit at
# the same places of the picture as the camera's.
# ponytail: a preview looked at while a file is saved shares the file's: the
# save forgets its faces once, and a face covered just then is completed from
# the previewed moment's (a third list for the preview, if that shows).
_WHOLE: dict = {False: [], True: []}
_WHOLE_LOCK = threading.Lock()
# Off while a video's frames are swapped by several threads at once (the path
# that writes every frame to disk): there is no frame before to go by.
_IN_ORDER = True


def _live() -> bool:
    """Whether this thread is Live's (and its faces therefore Live's)."""
    return bool(getattr(LIVE_THREAD, "on", False))


def forget_faces(live: bool = False) -> None:
    """Forget every remembered face of files and previews, or of Live: at the
    start of a file, a preview or a live session, whose faces are not the
    last one's."""
    with _WHOLE_LOCK:
        _WHOLE[live].clear()


def _in_the_open(alpha: np.ndarray, at: np.ndarray) -> np.ndarray:
    """How far each of the points ``at`` (x, y in the 128-px aligned face) has
    the face showing around it in the mask ``alpha``: 0 to 1 (SEEN_SHARES)."""
    r = SEEN_AROUND
    shows = np.array([alpha[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].mean() / 255.0 if 0 <= x < 128 and 0 <= y < 128 else 0.0
                      for x, y in np.rint(at).astype(int)])
    return np.clip((shows - SEEN_SHARES[0]) / (SEEN_SHARES[1] - SEEN_SHARES[0]), 0.0, 1.0)


def _remembered(kps: np.ndarray, now: float, live: bool) -> Optional[dict]:
    """The remembered face these key points belong to: the nearest of those
    whose eyes were within one eye distance of these and about as far apart.
    Called with _WHOLE_LOCK held."""
    faces = _WHOLE[live]
    faces[:] = [w for w in faces if now - w["at"] < WHOLE_KEEP_S]
    eyes, wide = kps[:2].mean(axis=0), float(np.linalg.norm(kps[1] - kps[0]))
    away = lambda w: float(np.linalg.norm(w["eyes"] - eyes))  # noqa: E731
    return min((w for w in faces if away(w) < w["wide"] and w["wide"] < 1.5 * wide and wide < 1.5 * w["wide"]),
               key=away, default=None)


def _aside(layout: np.ndarray) -> float:
    """The nose's place between the eyes, off the middle, in eye distances:
    which way and how far the head is turned (see ASIDE)."""
    return float((layout[2, 0] - layout[0, 0]) / max(1e-6, layout[1, 0] - layout[0, 0])) - 0.5


def _mask_noting(frame: Frame, M: np.ndarray, size: int, kps: np.ndarray, live: bool = False) -> Optional[np.ndarray]:
    """occlusion_alpha for ``M``, the ``size``-px alignment of ``kps``, with the
    memory of uncovered faces (Live's or the files') kept up to date: this
    view replaces the remembered one if it shows about as much, and is the
    mask the next frame reads what is covered from."""
    alpha = occlusion_alpha(frame, M, size)
    if alpha is None or not (live or _IN_ORDER):
        return alpha
    small = alpha if size == 128 else cv2.resize(alpha, (128, 128), interpolation=cv2.INTER_AREA)
    middle = _face_middle()
    shown = float((small * middle).sum() / (255.0 * middle.sum()))
    M128 = M * (128.0 / size)
    layout = kps @ M128[:, :2].T + M128[:, 2]
    open_ = _in_the_open(small, layout)
    in_the_open = bool(open_.min() >= 1.0)  # every key point
    sure = bool(open_[:3].min() >= 1.0)  # the eyes and the nose: how far the head is turned is read, not guessed
    aside = _aside(layout)
    now = time.monotonic()
    with _WHOLE_LOCK:
        mine = _remembered(kps, now, live)
        turned = mine is not None and abs(aside - _aside(mine["layout"])) > TURNED
        if mine is not None and in_the_open:
            mine["shown"] -= COVER_MISSING * (now - mine["at"]) / WHOLE_KEEP_S  # see WHOLE_SLACK
        if in_the_open and (turned or shown >= (WHOLE_FIRST if mine is None else mine["shown"] - WHOLE_SLACK)):
            if mine is None:
                mine = {"shown": 0.0, "asides": (aside, aside)}
                _WHOLE[live].append(mine)
            # Replaced, never written into: a copy handed out (_uncover) stays whole.
            mine.update(shown=shown if turned else max(shown, mine["shown"]), was=small, layout=layout,
                        crop=cv2.warpAffine(frame, M128, (128, 128), borderMode=cv2.BORDER_REPLICATE))
        if mine is not None:
            if sure:
                mine["asides"] = (aside, mine["asides"][0])
            there, before = mine["asides"]
            far_eye, near_corner = (1, 3) if aside > 0 else (0, 4)
            turning = min(open_[far_eye], open_[2]) < 1.0 and open_[near_corner] >= 1.0  # see ASIDE_TURNING
            far = abs(aside) >= ASIDE and max(abs(there), abs(there + GOING * (there - before))) >= (
                ASIDE - (ASIDE_TURNING if turning else 0.0))
            as_remembered = abs(there - _aside(mine["layout"])) <= TURNED  # see TURNED
            mine.update(at=now, eyes=kps[:2].mean(axis=0), wide=float(np.linalg.norm(kps[1] - kps[0])),
                        last=(M128, small), covered=(not in_the_open and as_remembered and not far
                                                     and shown < mine["shown"] - COVER_MISSING * (0.5 if mine.get("covered") else 1.0)))
            if not mine["covered"]:
                # How the face is turned and sized in the frame (a in _uncover),
                # from frames whose key points are all the face finder's own.
                back = cv2.invertAffineTransform(M128)
                mine["turn"] = complex(back[0, 0], back[1, 0])
    return alpha


def _done(value: Any) -> Future:
    done: Future = Future()
    done.set_result(value)
    return done


def _uncover(frame: Frame, kps: np.ndarray, size: int, live: bool = False) -> tuple:
    """``(key points, aligned crop)`` for swapping the face at ``kps`` at
    ``size`` px when something covered it a frame ago: the covered key points
    placed from the remembered face, the covered part of the crop taken from
    it (see above). ``(kps, None)`` for a face that was not covered, or of
    which no uncovered view is remembered: swap it as usual."""
    if not (live or _IN_ORDER):
        return kps, None
    with _WHOLE_LOCK:
        mine = _remembered(kps, time.monotonic(), live)
        whole = dict(mine) if mine is not None and mine["covered"] else None
    if whole is None:
        return kps, None

    def carried(M128: np.ndarray) -> np.ndarray:
        # The mask of the frame before, moved from its alignment to this one.
        there, mask = whole["last"]
        move = np.vstack([M128, [0, 0, 1]]) @ np.linalg.inv(np.vstack([there, [0, 0, 1]]))
        return cv2.warpAffine(mask, move[:2], (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    M128 = face_align.estimate_norm(kps, 128)
    alpha = carried(M128)
    # A key point is the face finder's own where the face shows around it; one
    # guessed under a hand often lands just beside the hand's edge.
    own = _in_the_open(alpha, kps @ M128[:, :2].T + M128[:, 2])
    if 0.0 < own.sum() and own.min() < 1.0:
        # A similarity is w = a*z + b in complex numbers: from the remembered
        # face's points (128-px aligned) to this frame's, each counted as far
        # as it is the finder's own, with a held near what it last was (turn).
        z = whole["layout"][:, 0] + 1j * whole["layout"][:, 1]
        w = kps[:, 0] + 1j * kps[:, 1]
        weight = np.sqrt(own)
        keep = np.sqrt(TURN_KEPT * float((np.abs(z - z.mean()) ** 2).sum()))
        (a, b), *_ = np.linalg.lstsq(np.vstack([np.stack([weight * z, weight], axis=1), [keep, 0]]),
                                     np.append(weight * w, keep * whole["turn"]), rcond=None)
        placed = a * z + b
        # With less than one point in the open there is little to place by:
        # the points then stay nearer the finder's (or the ones held for a lost face).
        by = (1.0 - own[:, None]) * min(1.0, float(own.sum()))
        kps = ((1.0 - by) * kps + by * np.stack([placed.real, placed.imag], axis=1)).astype(np.float32)
        if np.sort(own)[-2] >= 1.0:
            mine["turn"] = complex(a)  # two points in the open say how the face is turned and sized now
        M128 = face_align.estimate_norm(kps, 128)
        alpha = carried(M128)
    aimg = cv2.warpAffine(frame, M128 * (size / 128.0), (size, size), borderValue=0.0)  # as norm_crop2
    gone = cv2.multiply(whole["was"], 255 - alpha, scale=1.0 / 255.0)  # face then, covered now
    crop = whole["crop"]
    if size != 128:
        gone = cv2.resize(gone, (size, size), interpolation=cv2.INTER_LINEAR)
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    gone = cv2.merge([gone, gone, gone])
    aimg = cv2.add(cv2.multiply(aimg, 255 - gone, scale=1.0 / 255.0), cv2.multiply(crop, gone, scale=1.0 / 255.0))
    return kps, aimg


# CUDA graph swap session cache
_cuda_graph_session = {
    'session': None,
    'io_binding': None,
    'ort_input': None,
    'ort_latent': None,
    'recorded': False,
}
# Serializes CUDA-graph replay. The io_binding + ort_input/ort_latent are
# shared across threads and run_with_iobinding mutates GPU-side buffers;
# concurrent calls would produce wrong output.
_cuda_graph_lock = threading.RLock()


class _CudaGraphSessionAdapter:
    """Drop-in wrapper around an ONNX Runtime session.

    Routes ``.run()`` through CUDA graph replay when a recorded graph is
    available, and transparently proxies every other attribute to the
    underlying session so insightface's INSwapper sees an unchanged API.
    """

    def __init__(self, underlying):
        # Use object.__setattr__ to bypass our own __setattr__.
        object.__setattr__(self, "_underlying", underlying)

    def run(self, output_names, input_dict, **kwargs):
        if _cuda_graph_session['recorded']:
            try:
                keys = list(input_dict.keys())
                blob = input_dict[keys[0]]
                latent = input_dict[keys[1]]
                return [_cuda_graph_swap_inference(blob, latent)]
            except Exception:
                pass
        return self._underlying.run(output_names, input_dict, **kwargs)

    def __getattr__(self, name):
        return getattr(self._underlying, name)

    def __setattr__(self, name, value):
        setattr(self._underlying, name, value)


def _init_cuda_graph_session(model_path: str, swapper):
    """Create a CUDA-graph-enabled ONNX session for the swap model.

    CUDA graphs record the GPU kernel launch sequence once, then replay it
    with near-zero CPU overhead on subsequent runs.  Requires static input
    shapes (inswapper is always 1x3x128x128 + 1x512).
    """
    import onnxruntime as ort
    try:
        providers = [('CUDAExecutionProvider', {'enable_cuda_graph': '1'})]
        sess = ort.InferenceSession(model_path, providers=providers)

        # Pre-allocate GPU buffers with correct shapes
        inp_shape = (1, 3, swapper.input_size[1], swapper.input_size[0])
        latent_shape = (1, 512)
        dummy_inp = np.zeros(inp_shape, dtype=np.float32)
        dummy_lat = np.zeros(latent_shape, dtype=np.float32)

        ort_input = ort.OrtValue.ortvalue_from_numpy(dummy_inp, 'cuda', 0)
        ort_latent = ort.OrtValue.ortvalue_from_numpy(dummy_lat, 'cuda', 0)

        io = sess.io_binding()
        io.bind_ortvalue_input(swapper.input_names[0], ort_input)
        io.bind_ortvalue_input(swapper.input_names[1], ort_latent)
        io.bind_output(swapper.output_names[0], 'cuda', 0)

        # First run records the CUDA graph
        sess.run_with_iobinding(io)

        _cuda_graph_session['session'] = sess
        _cuda_graph_session['io_binding'] = io
        _cuda_graph_session['ort_input'] = ort_input
        _cuda_graph_session['ort_latent'] = ort_latent
        _cuda_graph_session['recorded'] = True

        # Wrap swapper.session in an adapter instead of rebinding
        # session.run. insightface's INSwapper.get() reads .run via the
        # session attribute, so either works; the adapter survives any
        # later attribute reads on the session and keeps the original
        # session object untouched.
        if not isinstance(swapper.session, _CudaGraphSessionAdapter):
            swapper.session = _CudaGraphSessionAdapter(swapper.session)

        import sys
        print(f"[{NAME}] CUDA graph session initialized (swap model)")
        sys.stdout.flush()
    except Exception as e:
        print(f"[{NAME}] CUDA graph init failed, using standard session: {e}")
        _cuda_graph_session['recorded'] = False


def _cuda_graph_swap_inference(blob: np.ndarray, latent: np.ndarray) -> np.ndarray:
    """Run swap model via CUDA graph replay — minimal CPU overhead."""
    cg = _cuda_graph_session
    with _cuda_graph_lock:
        cg['ort_input'].update_inplace(blob)
        cg['ort_latent'].update_inplace(latent)
        cg['session'].run_with_iobinding(cg['io_binding'])
        return cg['io_binding'].get_outputs()[0].numpy()


def _fast_paste_back(target_img: Frame, bgr_fake: np.ndarray, aimg: np.ndarray, M: np.ndarray,
                     occlusion: Any = None) -> Frame:
    """Paste bgr_fake back onto target_img via the inverse affine of M.

    ``occlusion``: (alignment, future) of a mask swap_face already started.

    Restricts work to the face bbox in output coordinates and warps a
    precomputed feathered alpha template per-frame instead of running a
    size-scaled erode+blur on the warped mask. Cost is O(crop_area) regardless
    of how much of the frame the face occupies.
    """
    h, w = target_img.shape[:2]
    face_h, face_w = aimg.shape[:2]
    # inswapper's aligned-face space is square (128x128). _get_soft_alpha
    # caches one NxN template per N, so fail loudly if that ever
    # stops being true rather than silently mis-warping the alpha mask.
    assert face_h == face_w, f"Expected square aligned face, got {face_h}x{face_w}"
    IM = cv2.invertAffineTransform(M)

    # Bbox in output coords from the affine corners of the aligned-face square.
    corners = np.array(
        [[0, 0], [face_w, 0], [face_w, face_h], [0, face_h]], dtype=np.float32
    )
    transformed = (IM[:, :2] @ corners.T).T + IM[:, 2]
    x1 = int(np.floor(transformed[:, 0].min()))
    x2 = int(np.ceil(transformed[:, 0].max()))
    y1 = int(np.floor(transformed[:, 1].min()))
    y2 = int(np.ceil(transformed[:, 1].max()))
    if x1 >= x2 or y1 >= y2:
        return target_img

    # Small interpolation margin only — the feather is baked into the template.
    pad = 2
    y1p, y2p = max(0, y1 - pad), min(h, y2 + pad + 1)
    x1p, x2p = max(0, x1 - pad), min(w, x2 + pad + 1)

    IM_crop = IM.copy()
    IM_crop[0, 2] -= x1p
    IM_crop[1, 2] -= y1p
    crop_w, crop_h = x2p - x1p, y2p - y1p

    soft_alpha = _get_soft_alpha(face_h)
    if getattr(modules.globals, "occlusion_mask", False):
        if occlusion is not None and np.array_equal(occlusion[0], M):
            mask = occlusion[1].result()
        else:
            mask = occlusion_alpha(target_img, M, face_h)
        if mask is not None:
            # Poisson Blend clones inside a fixed oval (_apply_poisson_blend) that
            # meets the original face at its edge: a jaw swapped past it shows a seam.
            template = _get_soft_alpha(face_h) if modules.globals.poisson_blend else _masked_alpha(face_h)
            soft_alpha = cv2.multiply(template, mask, scale=1.0 / 255.0)
    if COLOR_MATCH:
        original = cv2.warpAffine(target_img, M, (face_w, face_h), borderMode=cv2.BORDER_REPLICATE)
        measured = soft_alpha
        if x1 < 0 or y1 < 0 or x2 >= w or y2 >= h:
            # Past the frame's edge the model was given black (norm_crop2) and
            # `original` holds smeared edge colour: count only pixels in the frame.
            in_frame = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (face_w, face_h),
                                      flags=cv2.INTER_NEAREST)
            measured = cv2.min(soft_alpha, in_frame)
        bgr_fake = _match_colour(bgr_fake, original, measured)
    if SWAP_SHARPEN > 0 and face_h <= 128:  # 256-px output (boost, 256 models) is sharp already
        soft = cv2.GaussianBlur(bgr_fake, (0, 0), face_h / 128.0)
        bgr_fake = cv2.addWeighted(bgr_fake, 1.0 + SWAP_SHARPEN, soft, -SWAP_SHARPEN, 0)
    # Cubic: the face is enlarged here, and linear blurs it further.
    bgr_fake_crop = cv2.warpAffine(bgr_fake, IM_crop, (crop_w, crop_h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    alpha_crop = cv2.warpAffine(soft_alpha, IM_crop, (crop_w, crop_h), borderValue=0)

    target_crop = target_img[y1p:y2p, x1p:x2p]

    if _HAS_TORCH_CUDA:
        # Scale alpha to [0, 1] on device — cheaper to upload uint8 than float.
        mask_t = torch.from_numpy(alpha_crop).cuda().float().mul_(1.0 / 255.0).unsqueeze(2)
        fake_t = torch.from_numpy(bgr_fake_crop).float().cuda()
        tgt_t = torch.from_numpy(target_crop).float().cuda()
        blended = (mask_t * fake_t + (1.0 - mask_t) * tgt_t).to(torch.uint8).cpu().numpy()
        target_img[y1p:y2p, x1p:x2p] = blended
    else:
        # Fused uint8 blend via cv2 SIMD — no float32 round-trip.
        # Measured ~7-8× faster than the old numpy float32 path on a 1000×1000 crop.
        alpha_3c = cv2.merge([alpha_crop, alpha_crop, alpha_crop])
        inv_alpha = 255 - alpha_3c
        a_fake = cv2.multiply(bgr_fake_crop, alpha_3c, scale=1.0 / 255.0)
        a_tgt = cv2.multiply(target_crop, inv_alpha, scale=1.0 / 255.0)
        target_img[y1p:y2p, x1p:x2p] = cv2.add(a_fake, a_tgt)

    return target_img


# The last failure said and when: one cause is not said on every frame, but
# again every few seconds while it lasts (other messages overwrite the line).
_SWAP_FAILURE = (None, 0.0)
SWAP_FAILURE_REPEAT_S = 5.0


def _say_swap_failed(error: Exception) -> None:
    """The camera picture then shows the real face: say so where it is seen."""
    global _SWAP_FAILURE
    print(f"Error during face swap: {error}")
    said, at = _SWAP_FAILURE
    if repr(error) != said or time.monotonic() - at > SWAP_FAILURE_REPEAT_S:
        _SWAP_FAILURE = (repr(error), time.monotonic())
        update_status(f"The face swap failed, so the camera picture is shown as it is: {error}", NAME)


def swap_face(source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
    """Optimized face swapping with better memory management and performance."""
    # The trial: SLACK_S lets the frame a loop began be finished; past that the frame stays as it came.
    if not licence.spend(licence.SLACK_S):
        return temp_frame
    face_swapper = get_face_swapper()
    if face_swapper is None:
        update_status("Face swapper model not loaded or failed to load. Skipping swap.", NAME)
        return temp_frame

    # Safety check for faces
    if source_face is None or target_face is None:
        return temp_frame
    if not hasattr(source_face, 'normed_embedding') or source_face.normed_embedding is None:
        return temp_frame

    frame = temp_frame
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    occlusion = None
    try:
        if not frame.flags['C_CONTIGUOUS']:
            frame = np.ascontiguousarray(frame)

        directml = any("DmlExecutionProvider" in p for p in modules.globals.execution_providers)
        boost = _boost(face_swapper, target_face.kps)
        size = face_swapper.input_size[0] * boost
        kps = np.asarray(target_face.kps, dtype=np.float32)
        aimg = None
        mask_after = False
        if getattr(modules.globals, "occlusion_mask", False) and occlusion_mask_ready():
            # A face that something covered a frame ago: its key points placed
            # and its crop completed from how it last looked uncovered.
            live = _live()  # read here: the mask may run on another thread
            kps, aimg = _uncover(frame, kps, size, live)
            if set(modules.globals.execution_providers) <= _MASK_BESIDE_SWAP:
                # Start the mask now, on the alignment the swap below uses, so it
                # runs beside the swap model instead of after it.
                aligned = face_align.estimate_norm(kps, size)
                occlusion = (aligned, _OCCLUSION_POOL.submit(_mask_noting, frame, aligned, size, kps, live))
            else:
                mask_after = True

        # Use paste_back=False and our optimized paste-back
        if aimg is not None:
            M = face_align.estimate_norm(kps, size)
            bgr_fake = (_swap_tiles(face_swapper, source_face, aimg, boost) if boost > 1
                        else _swap_aligned_face(face_swapper, source_face, aimg))
        elif boost > 1:
            aimg, M = face_align.norm_crop2(frame, target_face.kps, size)
            bgr_fake = _swap_tiles(face_swapper, source_face, aimg, boost)
        elif directml:
            with modules.globals.dml_lock:
                bgr_fake, M = face_swapper.get(
                    frame, target_face, source_face, paste_back=False
                )
        else:
            bgr_fake, M = face_swapper.get(
                frame, target_face, source_face, paste_back=False
            )
        if mask_after and isinstance(bgr_fake, np.ndarray):
            # Where the paste made it before: after the swap, on this thread.
            occlusion = (M, _done(_mask_noting(frame, M, size, kps, live)))
    except Exception as e:
        if occlusion:
            occlusion[1].cancel()  # no swap to mask: drop the job if it has not started
        _say_swap_failed(e)
        return temp_frame

    if not isinstance(bgr_fake, np.ndarray):
        return temp_frame
    return paste_swapped_face(temp_frame, bgr_fake, M, target_face, occlusion)


def paste_swapped_face(temp_frame: Frame, bgr_fake: np.ndarray, M: np.ndarray, target_face: Face,
                       occlusion: Any = None) -> Frame:
    """Paste the swap model's aligned output back onto ``temp_frame``.

    ``M`` is the alignment of ``target_face`` in ``temp_frame``. The mouth
    mask, Poisson blend and opacity settings are applied here.
    """
    # _fast_paste_back writes in-place on the GPU path.  Only copy when
    # mouth_mask or opacity < 1 need an unmodified original.
    opacity = getattr(modules.globals, "opacity", 1.0)
    opacity = max(0.0, min(1.0, opacity))
    mouth_mask_enabled = getattr(modules.globals, "mouth_mask", False)
    poisson_blend_enabled = getattr(modules.globals, "poisson_blend", False)
    # Poisson blend's seamlessClone needs the genuine pre-swap frame as its
    # destination. Without this, original_frame aliases temp_frame, which
    # _fast_paste_back mutates in place — so seamlessClone would blend the
    # swapped face onto the already-swapped frame (no visible effect).
    needs_original = opacity < 1.0 or mouth_mask_enabled or poisson_blend_enabled
    if needs_original:
        original_frame = temp_frame.copy()
    else:
        original_frame = temp_frame

    if temp_frame.dtype != np.uint8:
        temp_frame = np.clip(temp_frame, 0, 255).astype(np.uint8)

    try:
        if not temp_frame.flags['C_CONTIGUOUS']:
            temp_frame = np.ascontiguousarray(temp_frame)

        # Pass a dummy aimg with correct shape — _fast_paste_back only uses aimg.shape
        # to create the white mask. Avoids redundant norm_crop2 (~0.6ms).
        _face_size = bgr_fake.shape[0]
        _aimg_dummy = np.empty((_face_size, _face_size, 3), dtype=np.uint8)

        swapped_frame = _fast_paste_back(temp_frame, bgr_fake, _aimg_dummy, M, occlusion)

    except Exception as e:
        _say_swap_failed(e)
        return original_frame

    # --- Post-swap Processing (Masking, Opacity, etc.) ---
    # Now, work with the guaranteed uint8 'swapped_frame'

    if mouth_mask_enabled: # Check if mouth_mask is enabled
        # Create a mask for the target face
        face_mask = create_face_mask(target_face, original_frame) # Use original_frame for mask creation geometry

        # Create the mouth mask using the ORIGINAL frame (before swap) for cutout
        mouth_mask, mouth_cutout, mouth_box, lower_lip_polygon = (
            create_lower_mouth_mask(target_face, original_frame) # Use original_frame for real mouth cutout
        )

        # Apply the mouth area only if mouth_cutout exists
        if mouth_cutout is not None and mouth_box != (0,0,0,0):
            # Apply mouth area (from original) onto the 'swapped_frame'
            swapped_frame = apply_mouth_area(
                swapped_frame, mouth_cutout, mouth_box, face_mask, lower_lip_polygon
            )

            # Draw bounding box only while slider is being dragged
            if getattr(modules.globals, "show_mouth_mask_box", False):
                mouth_mask_data = (mouth_mask, mouth_cutout, mouth_box, lower_lip_polygon)
                swapped_frame = draw_mouth_mask_visualization(
                    swapped_frame, target_face, mouth_mask_data
                )
        
    # --- Poisson Blending ---
    # Mask derived from the swap's own affine (M) + swapped pixels (bgr_fake),
    # so it tracks the swapped face exactly per-frame — no landmark jitter,
    # no EMA, no lag. See _apply_poisson_blend.
    if getattr(modules.globals, "poisson_blend", False):
        swapped_frame = _apply_poisson_blend(
            swapped_frame, original_frame, target_face, M, bgr_fake
        )

    # Apply opacity blend between the original frame and the swapped frame
    if opacity >= 1.0:
        return swapped_frame.astype(np.uint8)

    # Blend the original_frame with the (potentially mouth-masked) swapped_frame
    final_swapped_frame = gpu_add_weighted(original_frame.astype(np.uint8), 1 - opacity, swapped_frame.astype(np.uint8), opacity, 0)
    return final_swapped_frame.astype(np.uint8)


class AsyncLiveSwapper:
    """Run the swap model off the live preview's processing thread.

    ``swap()`` does not wait for the swap model once there is a result to
    paste. It hands the current face crop
    to a background thread, which only ever works on the newest crop, and
    pastes the most recent model output using the *current* frame's alignment
    (the occlusion mask, when on, is computed here on the current frame, so
    it follows a moving hand: one occluder pass per frame). The
    preview runs at detection speed instead of model speed, so it stays
    responsive while the face itself (expression, mouth, eyes) refreshes only
    as fast as the model runs, one inference behind. On slow hardware that lag
    can be seconds. Meant for hardware where the model is the bottleneck: CPU,
    Apple Silicon, older GPUs. The live preview uses it for its single-face
    path only.
    """

    # Beyond these changes since the previous frame the target is taken to be
    # a different face (the detector switched people), and the result made for
    # the previous face is not pasted: eye-center movement, in inter-ocular
    # distances, and the ratio between the two inter-ocular distances.
    MAX_TARGET_JUMP = 2.0
    MAX_TARGET_SCALE = 1.5
    # ...between two frames no further apart than this. After a longer gap (a
    # frame that waited for the model) a head has simply moved that far, and
    # clearing would make every frame wait a whole pass for as long as it moves.
    TARGET_JUMP_WINDOW_S = 0.25
    # With nothing to paste yet (Live just started, the face came back, a new
    # photo) a frame waits this long at most for the model, as every frame
    # does without Smooth mode. Passing it through instead showed the real
    # face for one model pass: 0.2 s on a slow card, most of a second on a CPU.
    FIRST_RESULT_WAIT_S = 5.0

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        # Crops are numbered; the model thread says which one it finished last.
        self._done = threading.Condition(self._lock)
        self._queued = self._finished = 0
        # Bumped by clear(); a result from an older generation is dropped.
        self._generation = 0
        self._result: Optional[Tuple[Face, np.ndarray]] = None
        # Eye center and inter-ocular distance of the previous target.
        self._last_eyes: Optional[Tuple[np.ndarray, float]] = None
        self._last_eyes_at = 0.0
        self._thread = threading.Thread(
            target=self._run, name="DLC.ASYNC-SWAP", daemon=True
        )
        self._thread.start()

    def swap(self, source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
        """Paste the latest result for ``source_face`` onto ``target_face``.

        Waits for a first result (FIRST_RESULT_WAIT_S at most); returns
        ``temp_frame`` unchanged if there is none after that.
        """
        if not licence.spend(licence.SLACK_S):  # the trial, as in swap_face
            return temp_frame
        # The model thread loads the model; until it has, frames pass through
        # rather than this call waiting for it.
        face_swapper = FACE_SWAPPER
        if face_swapper is None or source_face is None or target_face is None:
            return temp_frame
        if getattr(source_face, "normed_embedding", None) is None:
            return temp_frame

        # Match swap_face(): norm_crop2()/warpAffine expects an 8-bit,
        # contiguous frame, and the caller may hand us a view.
        frame = temp_frame
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        try:
            kps = np.asarray(target_face.kps, dtype=np.float32)
            size = face_swapper.input_size[0]
            aimg = None
            masked = getattr(modules.globals, "occlusion_mask", False) and occlusion_mask_ready()
            if masked:
                kps, aimg = _uncover(frame, kps, size, _live())  # a face something covered a frame ago: completed
            if aimg is None:
                aimg, M = face_align.norm_crop2(frame, kps, size)
            else:
                M = face_align.estimate_norm(kps, size)
        except Exception as e:
            print(f"Error during face swap: {e}")
            return frame

        if self._is_new_target(kps):
            self.clear()
        with self._lock:
            self._queued += 1
            mine = self._queued
            job = (self._generation, face_swapper, source_face, aimg, mine)
            result = self._result
        _put_latest(self._jobs, job)

        def usable(result) -> bool:
            # A result made for a previous source image must not be pasted.
            return (result is not None and result[0] is source_face
                    and result[1].shape[0] == face_swapper.input_size[0])

        if not usable(result) and self.FIRST_RESULT_WAIT_S:
            with self._done:
                self._done.wait_for(lambda: self._finished >= mine, self.FIRST_RESULT_WAIT_S)
                result = self._result
        if not usable(result):
            return frame
        if not masked:
            return paste_swapped_face(frame, result[1], M, target_face)
        try:  # the mask the paste made itself before, on this thread as then: here it is noted too
            alpha = _mask_noting(frame, M, size, kps, _live())
        except Exception as e:
            _say_swap_failed(e)
            return frame
        return paste_swapped_face(frame, result[1], M, target_face, (M, _done(alpha)))

    def clear(self) -> None:
        """Forget the current result and any waiting crop, e.g. because the
        face was lost."""
        with self._lock:
            self._generation += 1
            self._result = None
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        """Stop the model thread, waiting for an inference in progress."""
        self.clear()
        _put_latest(self._jobs, None)
        self._thread.join()

    def _is_new_target(self, kps: np.ndarray) -> bool:
        center = kps[:2].mean(axis=0)
        distance = float(np.linalg.norm(kps[0] - kps[1]))
        previous, seen_at = self._last_eyes, self._last_eyes_at
        self._last_eyes, self._last_eyes_at = (center, distance), time.perf_counter()
        if previous is None or previous[1] <= 0 or distance <= 0:
            return previous is not None
        if self._last_eyes_at - seen_at > self.TARGET_JUMP_WINDOW_S:
            return False
        scale = distance / previous[1]
        return (
            float(np.linalg.norm(center - previous[0])) > self.MAX_TARGET_JUMP * previous[1]
            or not 1 / self.MAX_TARGET_SCALE <= scale <= self.MAX_TARGET_SCALE
        )

    def _run(self) -> None:
        try:
            get_face_swapper()
        except Exception as e:
            print(f"Error loading face swapper: {e}")
        while True:
            job = self._jobs.get()
            if job is None:
                return
            generation, face_swapper, source_face, aimg, number = job
            with self._lock:
                current = generation == self._generation
            bgr_fake = None
            if current:
                try:
                    bgr_fake = _swap_aligned_face(face_swapper, source_face, aimg)
                except Exception as e:
                    _say_swap_failed(e)
            with self._done:
                if generation == self._generation:
                    # After a failed inference show the unswapped frame, as
                    # swap_face() does, instead of freezing the last result.
                    self._result = None if bgr_fake is None else (source_face, bgr_fake)
                self._finished = number
                self._done.notify_all()


def _put_latest(jobs: queue.Queue, job: Any) -> None:
    """Put ``job`` in the one-slot queue ``jobs``, replacing a waiting one."""
    while True:
        try:
            jobs.put_nowait(job)
            return
        except queue.Full:
            try:
                jobs.get_nowait()
            except queue.Empty:
                pass


def _swap_aligned_face(face_swapper: Any, source_face: Face, aimg: np.ndarray) -> np.ndarray:
    """Run the swap model on an already aligned crop, as INSwapper.get() does.

    Mirrors insightface 0.7.3's aligned-face path (blob, emap projection,
    session.run); keep this in step if the pinned insightface version changes.
    """
    if isinstance(face_swapper, _Swapper256):
        if any("DmlExecutionProvider" in p for p in modules.globals.execution_providers):
            with modules.globals.dml_lock:
                return face_swapper.swap_aligned(source_face, aimg)
        return face_swapper.swap_aligned(source_face, aimg)
    blob = cv2.dnn.blobFromImage(
        aimg,
        1.0 / face_swapper.input_std,
        face_swapper.input_size,
        (face_swapper.input_mean,) * 3,
        swapRB=True,
    )
    latent = source_face.normed_embedding.reshape((1, -1))
    latent = np.dot(latent, face_swapper.emap)
    latent /= np.linalg.norm(latent)
    inputs = {face_swapper.input_names[0]: blob, face_swapper.input_names[1]: latent}
    session = face_swapper.session
    if isinstance(session, _CudaGraphSessionAdapter):
        # Replaying the captured graph from this thread races the detector's
        # CUDA work on the default stream and fails with "operation not
        # permitted when stream is capturing" (ORT CUDA failure 900). The
        # plain session is only a couple of ms slower.
        session = session._underlying
    if any("DmlExecutionProvider" in p for p in modules.globals.execution_providers):
        with modules.globals.dml_lock:
            pred = session.run(face_swapper.output_names, inputs)[0]
    else:
        pred = session.run(face_swapper.output_names, inputs)[0]
    bgr_fake = np.clip(255 * pred.transpose((0, 2, 3, 1))[0], 0, 255).astype(np.uint8)
    return np.ascontiguousarray(bgr_fake[:, :, ::-1])


def _swap_tiles(face_swapper: Any, source_face: Face, aimg: np.ndarray, k: int) -> np.ndarray:
    """inswapper on each of the k*k interleaved 128-px sub-grids of ``aimg``
    (128k px, aligned), put back together: a 128k-px swap (see SWAP_BOOST)."""
    tiles = aimg.reshape(128, k, 128, k, 3).transpose(1, 3, 0, 2, 4).reshape(k * k, 128, 128, 3)
    out = np.stack([_swap_aligned_face(face_swapper, source_face, np.ascontiguousarray(t)) for t in tiles])
    return np.ascontiguousarray(out.reshape(k, k, 128, 128, 3).transpose(2, 0, 3, 1, 4).reshape(128 * k, 128 * k, 3))


def keep_live_choices() -> None:
    """Makes now the choices Live makes from the swap model's speed (Smooth
    mode, 256 px for close faces), so the window can save them before Live
    starts. Left to Live's first close face, the 256-px one was never saved
    and could differ from one start to the next."""
    swapper = FACE_SWAPPER
    pass_ms = getattr(swapper, "dlc_pass_ms", None)
    if swapper is None:
        return
    live_needs_smooth()
    if pass_ms is not None and not isinstance(swapper, _Swapper256) and swapper.input_size[0] == 128:
        _kept("live_256", swapper.session, lambda: pass_ms <= LIVE_BOOST_PASS_MS, _timed_idle(swapper))


def _boost(face_swapper: Any, kps: np.ndarray) -> int:
    """2 to swap this face at 256 px in 4 inswapper passes, else 1 (SWAP_BOOST)."""
    if SWAP_BOOST == "0" or isinstance(face_swapper, _Swapper256) or face_swapper.input_size[0] != 128:
        return 1
    M = face_align.estimate_norm(np.asarray(kps, dtype=np.float32), 128)
    if np.sqrt(abs(np.linalg.det(M[:, :2]))) * BOOST_MIN_SCALE > 1.0:  # crop px per frame px
        return 1  # drawn under 1.2x 128 px: 128 is enough
    if SWAP_BOOST == "1":
        return 2
    pass_ms = getattr(face_swapper, "dlc_pass_ms", None)  # timed at load: _inswapper_note
    if pass_ms is None:
        return 1
    if getattr(LIVE_THREAD, "on", False):
        return 2 if _kept("live_256", face_swapper.session, lambda: pass_ms <= LIVE_BOOST_PASS_MS,
                          _timed_idle(face_swapper)) else 1
    return 2 if pass_ms <= FILE_BOOST_PASS_MS else 1


# --- START: Mac M1-M5 Optimized Face Detection ---
def get_faces_optimized(frame: Frame, use_cache: bool = True) -> Optional[List[Face]]:
    """Optimized face detection for live mode on Apple Silicon"""
    global LAST_DETECTION_TIME, FACE_DETECTION_CACHE
    
    if not use_cache or not IS_APPLE_SILICON:
        # Standard detection
        if modules.globals.many_faces:
            return get_many_faces(frame)
        else:
            face = get_one_face(frame)
            return [face] if face else None
    
    # Adaptive detection rate for live mode
    current_time = time.time()
    time_since_last = current_time - LAST_DETECTION_TIME
    
    # Skip detection if too soon (adaptive frame skipping)
    if time_since_last < DETECTION_INTERVAL and FACE_DETECTION_CACHE:
        return FACE_DETECTION_CACHE.get('faces')
    
    # Perform detection
    LAST_DETECTION_TIME = current_time
    if modules.globals.many_faces:
        faces = get_many_faces(frame)
    else:
        face = get_one_face(frame)
        faces = [face] if face else None
    
    # Cache results
    FACE_DETECTION_CACHE['faces'] = faces
    FACE_DETECTION_CACHE['timestamp'] = current_time
    
    return faces
# --- END: Mac M1-M5 Optimized Face Detection ---

# --- START: Helper function for interpolation and sharpening ---
def apply_post_processing(current_frame: Frame, swapped_face_bboxes: List[np.ndarray]) -> Frame:
    """Applies sharpening and interpolation with Apple Silicon optimizations."""
    global PREVIOUS_FRAME_RESULT

    sharpness_value = getattr(modules.globals, "sharpness", 0.0)
    enable_interpolation = getattr(modules.globals, "enable_interpolation", False)

    # Skip copy when no post-processing is active (a blend weight of 0 or 1 is no blend)
    blending = enable_interpolation and 0 < getattr(modules.globals, "interpolation_weight", 0.2) < 1
    if sharpness_value <= 0.0 and not blending:
        PREVIOUS_FRAME_RESULT = None
        return current_frame

    processed_frame = current_frame.copy()

    # 1. Apply Sharpening (if enabled) with optimized kernel for Apple Silicon
    sharpness_value = getattr(modules.globals, "sharpness", 0.0)
    if sharpness_value > 0.0 and swapped_face_bboxes:
        height, width = processed_frame.shape[:2]
        for bbox in swapped_face_bboxes:
            # Ensure bbox is iterable and has 4 elements
            if not hasattr(bbox, '__iter__') or len(bbox) != 4:
                # print(f"Warning: Invalid bbox format for sharpening: {bbox}") # Debug
                continue
            x1, y1, x2, y2 = bbox
            # Ensure coordinates are integers and within bounds
            try:
                 x1, y1 = max(0, int(x1)), max(0, int(y1))
                 x2, y2 = min(width, int(x2)), min(height, int(y2))
            except ValueError:
                # print(f"Warning: Could not convert bbox coordinates to int: {bbox}") # Debug
                continue


            if x2 <= x1 or y2 <= y1:
                continue

            face_region = processed_frame[y1:y2, x1:x2]
            if face_region.size == 0:
                continue

            # Apply sharpening (GPU-accelerated when CUDA OpenCV is available)
            try:
                sigma = 2 if IS_APPLE_SILICON else 3
                sharpened_region = gpu_sharpen(face_region, strength=sharpness_value, sigma=sigma)
                processed_frame[y1:y2, x1:x2] = sharpened_region
            except cv2.error:
                pass


    # 2. Apply Interpolation (if enabled)
    enable_interpolation = getattr(modules.globals, "enable_interpolation", False)
    interpolation_weight = getattr(modules.globals, "interpolation_weight", 0.2)

    final_frame = processed_frame # Start with the current (potentially sharpened) frame

    if enable_interpolation and 0 < interpolation_weight < 1:
        if PREVIOUS_FRAME_RESULT is not None and PREVIOUS_FRAME_RESULT.shape == processed_frame.shape and PREVIOUS_FRAME_RESULT.dtype == processed_frame.dtype:
            # Perform interpolation
            try:
                 final_frame = gpu_add_weighted(
                    PREVIOUS_FRAME_RESULT, 1.0 - interpolation_weight,
                    processed_frame, interpolation_weight,
                    0
                 )
                 # Ensure final frame is uint8
                 final_frame = np.clip(final_frame, 0, 255).astype(np.uint8)
            except cv2.error as interp_e:
                 # print(f"Warning: OpenCV error during interpolation: {interp_e}") # Debug
                 final_frame = processed_frame # Use current frame if interpolation fails
                 PREVIOUS_FRAME_RESULT = None # Reset state if error occurs

            # Update the state for the next frame *with the interpolated result*
            PREVIOUS_FRAME_RESULT = final_frame.copy()
        else:
            # If previous frame invalid or doesn't match, use current frame and update state
            if PREVIOUS_FRAME_RESULT is not None and PREVIOUS_FRAME_RESULT.shape != processed_frame.shape:
                # print("Info: Frame shape changed, resetting interpolation state.") # Debug
                pass
            PREVIOUS_FRAME_RESULT = processed_frame.copy()
    else:
         # Interpolation is off or weight is invalid — no need to cache
         PREVIOUS_FRAME_RESULT = None


    return final_frame
# --- END: Helper function for interpolation and sharpening ---


def process_frame(source_face: Face, temp_frame: Frame, target_face: Face = None) -> Frame:
    """Process a single frame, swapping source_face onto detected target(s).

    Args:
        target_face: Pre-detected target face. When provided, skips the
            internal face detection call (saves ~30-40ms per frame).
            Ignored when many_faces mode is active.
    """
    if getattr(modules.globals, "opacity", 1.0) == 0:
        global PREVIOUS_FRAME_RESULT
        PREVIOUS_FRAME_RESULT = None
        return temp_frame

    processed_frame = temp_frame
    swapped_face_bboxes = []

    if modules.globals.many_faces:
        many_faces = get_many_faces(processed_frame)
        if many_faces:
            current_swap_target = processed_frame.copy()
            for face in many_faces:
                current_swap_target = swap_face(source_face, face, current_swap_target)
                if face is not None and hasattr(face, "bbox") and face.bbox is not None:
                    swapped_face_bboxes.append(face.bbox.astype(int))
            processed_frame = current_swap_target
    else:
        if target_face is None:
            target_face = get_one_face(processed_frame)
        if target_face:
            processed_frame = swap_face(source_face, target_face, processed_frame)
            if hasattr(target_face, "bbox") and target_face.bbox is not None:
                swapped_face_bboxes.append(target_face.bbox.astype(int))

    final_frame = apply_post_processing(processed_frame, swapped_face_bboxes)
    return final_frame


def process_frame_v2(temp_frame: Frame, temp_frame_path: str = "") -> Frame:
    """Handles complex mapping scenarios (map_faces=True) and live streams."""
    if getattr(modules.globals, "opacity", 1.0) == 0:
        # If opacity is 0, no swap happens, so no post-processing needed.
        # Also reset interpolation state if it was active.
        global PREVIOUS_FRAME_RESULT
        PREVIOUS_FRAME_RESULT = None
        return temp_frame

    processed_frame = temp_frame # Start with the input frame
    swapped_face_bboxes = [] # Keep track of where swaps happened

    # Determine source/target pairs based on mode
    source_target_pairs = []

    # Ensure maps exist before accessing them
    source_target_map = getattr(modules.globals, "source_target_map", None)
    simple_map = getattr(modules.globals, "simple_map", None)

    # Check if target is a file path (image or video) or live stream
    is_file_target = modules.globals.target_path and (is_image(modules.globals.target_path) or is_video(modules.globals.target_path))

    if is_file_target:
        # Processing specific image or video file with pre-analyzed maps
        if source_target_map:
            if modules.globals.many_faces:
                source_face = default_source_face() # Use default source for all targets
                if source_face:
                    for map_data in source_target_map:
                        if is_image(modules.globals.target_path):
                            target_info = map_data.get("target", {})
                            if target_info: # Check if target info exists
                                target_face = target_info.get("face")
                                if target_face:
                                    source_target_pairs.append((source_face, target_face))
                        elif is_video(modules.globals.target_path):
                             # Find faces for the current frame_path in video map
                             target_frames_data = map_data.get("target_faces_in_frame", [])
                             if target_frames_data: # Check if frame data exists
                                 target_frames = [f for f in target_frames_data if f and f.get("location") == temp_frame_path]
                                 for frame_data in target_frames:
                                     faces_in_frame = frame_data.get("faces", [])
                                     if faces_in_frame: # Check if faces exist
                                         for target_face in faces_in_frame:
                                             source_target_pairs.append((source_face, target_face))
            else: # Single face or specific mapping
                 for map_data in source_target_map:
                    source_info = map_data.get("source", {})
                    if not source_info:
                        continue # Skip if no source info
                    source_face = source_info.get("face")
                    if not source_face:
                        continue # Skip if no source defined for this map entry

                    if is_image(modules.globals.target_path):
                        target_info = map_data.get("target", {})
                        if target_info:
                           target_face = target_info.get("face")
                           if target_face:
                              source_target_pairs.append((source_face, target_face))
                    elif is_video(modules.globals.target_path):
                        target_frames_data = map_data.get("target_faces_in_frame", [])
                        if target_frames_data:
                           target_frames = [f for f in target_frames_data if f and f.get("location") == temp_frame_path]
                           for frame_data in target_frames:
                               faces_in_frame = frame_data.get("faces", [])
                               if faces_in_frame:
                                  for target_face in faces_in_frame:
                                      source_target_pairs.append((source_face, target_face))

    else:
        # Live stream or webcam processing (analyze faces on the fly)
        detected_faces = get_many_faces(processed_frame)
        if detected_faces:
            if modules.globals.many_faces:
                 source_face = default_source_face() # Use default source for all detected targets
                 if source_face:
                     for target_face in detected_faces:
                        source_target_pairs.append((source_face, target_face))
            elif simple_map:
                # Use simple_map (source_faces <-> target_embeddings)
                source_faces = simple_map.get("source_faces", [])
                target_embeddings = simple_map.get("target_embeddings", [])

                if source_faces and target_embeddings and len(source_faces) == len(target_embeddings):
                     # Match detected faces to the closest target embedding
                     if len(detected_faces) <= len(target_embeddings):
                          # More targets defined than detected - match each detected face
                          for detected_face in detected_faces:
                              if detected_face.normed_embedding is None:
                                  continue
                              closest_idx, _ = find_closest_centroid(target_embeddings, detected_face.normed_embedding)
                              if 0 <= closest_idx < len(source_faces):
                                  source_target_pairs.append((source_faces[closest_idx], detected_face))
                     else:
                          # More faces detected than targets defined - match each target embedding to closest detected face
                          detected_embeddings = [f.normed_embedding for f in detected_faces if f.normed_embedding is not None]
                          detected_faces_with_embedding = [f for f in detected_faces if f.normed_embedding is not None]
                          if not detected_embeddings:
                              return processed_frame # No embeddings to match

                          for i, target_embedding in enumerate(target_embeddings):
                              if 0 <= i < len(source_faces): # Ensure source face exists for this embedding
                                 closest_idx, _ = find_closest_centroid(detected_embeddings, target_embedding)
                                 if 0 <= closest_idx < len(detected_faces_with_embedding):
                                     source_target_pairs.append((source_faces[i], detected_faces_with_embedding[closest_idx]))
            else: # Fallback: if no map, use default source for the single detected face (if any)
                source_face = default_source_face()
                target_face = get_one_face(processed_frame, detected_faces) # Use faces already detected
                if source_face and target_face:
                    source_target_pairs.append((source_face, target_face))


    # Perform swaps based on the collected pairs
    current_swap_target = processed_frame.copy() # Apply swaps sequentially
    for source_face, target_face in source_target_pairs:
        if source_face and target_face:
            current_swap_target = swap_face(source_face, target_face, current_swap_target)
            if target_face is not None and hasattr(target_face, "bbox") and target_face.bbox is not None:
                swapped_face_bboxes.append(target_face.bbox.astype(int))
    processed_frame = current_swap_target # Assign final result


    # Apply sharpening and interpolation
    final_frame = apply_post_processing(processed_frame, swapped_face_bboxes)

    return final_frame


def process_frames(
    source_path: str, temp_frame_paths: List[str], progress: Any = None
) -> None:
    """
    Processes a list of frame paths (typically for video).
    Optimized with better memory management and caching.
    Iterates through frames, applies the appropriate swapping logic based on globals,
    and saves the result back to the frame path. Handles multi-threading via caller.
    """
    # Determine which processing function to use based on map_faces global setting
    use_v2 = getattr(modules.globals, "map_faces", False)
    source_face = None # Initialize source_face

    # --- Pre-load source face only if needed (Simple Mode: map_faces=False) ---
    if not use_v2:
        if not source_path or not os.path.exists(source_path):
            update_status(f"Error: Source path invalid or not provided for simple mode: {source_path}", NAME)
            # Log the error but allow proceeding; subsequent check will stop processing.
        else:
            try:
                source_face = get_source_face(source_path)
                if source_face is None:
                    update_status(f"Warning: could not read a face from the source image {source_path}. Swaps will be skipped.", NAME)
            except Exception as e:
                # Print the specific exception caught
                import traceback
                print(f"{NAME}: Caught exception during source image processing for {source_path}:")
                traceback.print_exc() # Print the full traceback
                update_status(f"Error during source image reading or analysis {source_path}: {e}", NAME)
                # Log general exception during the process

    total_frames = len(temp_frame_paths)
    # update_status(f"Processing {total_frames} frames. Use V2 (map_faces): {use_v2}", NAME) # Optional Debug

    # --- Stop processing entirely if in Simple Mode and source face is invalid ---
    if not use_v2 and source_face is None:
        update_status("Halting video processing: Invalid or no face detected in source image for simple mode.", NAME)
        if progress:
            # Ensure the progress bar completes if it was started
            remaining_updates = total_frames - progress.n if hasattr(progress, 'n') else total_frames
            if remaining_updates > 0:
                progress.update(remaining_updates)
        return # Exit the function entirely

    # --- Process each frame path provided in the list ---
    # Note: In the current core.py multi_process_frame, temp_frame_paths will usually contain only ONE path per call.
    for i, temp_frame_path in enumerate(temp_frame_paths):
        # update_status(f"Processing frame {i+1}/{total_frames}: {os.path.basename(temp_frame_path)}", NAME) # Optional Debug

        # Read the target frame
        temp_frame = None
        try:
            temp_frame = imread_unicode(temp_frame_path)
            if temp_frame is None:
                print(f"{NAME}: Error: Could not read frame: {temp_frame_path}, skipping.")
                if progress:
                    progress.update(1)
                continue # Skip this frame if read fails
        except Exception as read_e:
            print(f"{NAME}: Error reading frame {temp_frame_path}: {read_e}, skipping.")
            if progress:
                progress.update(1)
            continue

        # Select processing function and execute
        result_frame = None
        try:
            if use_v2:
                # V2 uses global maps and needs the frame path for lookup in video mode
                # update_status(f"Using process_frame_v2 for: {os.path.basename(temp_frame_path)}", NAME) # Optional Debug
                result_frame = process_frame_v2(temp_frame, temp_frame_path)
            else:
                # Simple mode uses the pre-loaded source_face (already checked for validity above)
                # update_status(f"Using process_frame (simple) for: {os.path.basename(temp_frame_path)}", NAME) # Optional Debug
                result_frame = process_frame(source_face, temp_frame) # source_face is guaranteed to be valid here

            # Check if processing actually returned a frame
            if result_frame is None:
                 print(f"{NAME}: Warning: Processing returned None for frame {temp_frame_path}. Using original.")
                 result_frame = temp_frame

        except Exception as proc_e:
            print(f"{NAME}: Error processing frame {temp_frame_path}: {proc_e}")
            # import traceback # Optional for detailed debugging
            # traceback.print_exc()
            result_frame = temp_frame # Use original frame on processing error

        # Write the result back to the same frame path with optimized compression
        try:
            # Use PNG compression level 3 (faster) instead of default 9
            write_success = imwrite_unicode(temp_frame_path, result_frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not write_success:
                print(f"{NAME}: Error: Failed to write processed frame to {temp_frame_path}")
        except Exception as write_e:
            print(f"{NAME}: Error writing frame {temp_frame_path}: {write_e}")
        
        # Free memory immediately after processing
        del temp_frame
        if result_frame is not None:
            del result_frame

        # Update progress bar
        if progress:
            progress.update(1)
        # else: # Basic console progress (optional)
        #     if (i + 1) % 10 == 0 or (i + 1) == total_frames: # Update every 10 frames or on last frame
        #        update_status(f"Processed frame {i+1}/{total_frames}", NAME)


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    """Processes a single target image."""
    # --- Reset interpolation state for single image processing ---
    global PREVIOUS_FRAME_RESULT
    PREVIOUS_FRAME_RESULT = None
    # ---
    forget_faces()

    use_v2 = getattr(modules.globals, "map_faces", False)

    # Read target first
    try:
        target_frame = imread_unicode(target_path)
        if target_frame is None:
            update_status(f"Error: Could not read target image: {target_path}", NAME)
            return
    except Exception as read_e:
        update_status(f"Error reading target image {target_path}: {read_e}", NAME)
        return

    result = None
    try:
        if use_v2:
            if getattr(modules.globals, "many_faces", False):
                 update_status("Processing image with 'map_faces' and 'many_faces'. Using pre-analysis map.", NAME)
            # V2 processes based on global maps, doesn't need source_path here directly
            # Assumes maps are pre-populated. Pass target_path for map lookup.
            result = process_frame_v2(target_frame, target_path)

        else: # Simple mode
            try:
                source_face = get_source_face(source_path)
                if source_face is None:
                    update_status(f"Error: could not read a face from the source image: {source_path}", NAME)
                    return
            except Exception as src_e:
                 update_status(f"Error reading or analyzing source image {source_path}: {src_e}", NAME)
                 return

            result = process_frame(source_face, target_frame)

        # Write the result if processing was successful
        if result is not None:
            write_success = imwrite_unicode(output_path, result)
            if write_success:
                update_status(f"Output image saved to: {output_path}", NAME)
            else:
                update_status(f"Error: Failed to write output image to {output_path}", NAME)
        else:
            # This case might occur if process_frame/v2 returns None unexpectedly
            update_status("Image processing failed (result was None).", NAME)

    except Exception as proc_e:
         update_status(f"Error during image processing: {proc_e}", NAME)
         # import traceback
         # traceback.print_exc()


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    """Sets up and calls the frame processing for video."""
    # --- Reset interpolation state before starting video processing ---
    global PREVIOUS_FRAME_RESULT
    PREVIOUS_FRAME_RESULT = None
    # ---
    forget_faces()

    mode_desc = "'map_faces'" if getattr(modules.globals, "map_faces", False) else "'simple'"
    if getattr(modules.globals, "map_faces", False) and getattr(modules.globals, "many_faces", False):
        mode_desc += " and 'many_faces'. Using pre-analysis map."
    update_status(f"Processing video with {mode_desc} mode.", NAME)

    # Pass the correct source_path (needed for simple mode in process_frames)
    # The core processing logic handles calling the right frame function (process_frames)
    global _IN_ORDER
    _IN_ORDER = modules.globals.execution_threads <= 1  # several threads: frames come in any order
    try:
        modules.processors.frame.core.process_video(
            source_path, temp_frame_paths, process_frames # Pass the newly modified process_frames
        )
    finally:
        _IN_ORDER = True

# ==========================
# MASKING FUNCTIONS (Mostly unchanged, added safety checks and minor improvements)
# ==========================

def create_lower_mouth_mask(
    face: Face, frame: Frame
) -> (np.ndarray, np.ndarray, tuple, np.ndarray):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mouth_cutout = None
    lower_lip_polygon = None # Initialize
    mouth_box = (0,0,0,0) # Initialize

    # Validate face and landmarks
    if face is None or not hasattr(face, 'landmark_2d_106'):
        # print("Warning: Invalid face object passed to create_lower_mouth_mask.")
        return mask, mouth_cutout, mouth_box, lower_lip_polygon

    landmarks = face.landmark_2d_106

    # Check landmark validity
    if landmarks is None or not isinstance(landmarks, np.ndarray) or landmarks.shape[0] < 106:
        # print("Warning: Invalid or insufficient landmarks for mouth mask.")
        return mask, mouth_cutout, mouth_box, lower_lip_polygon

    try: # Wrap main logic in try-except
        # Outer mouth/lip landmarks (52-63) — the lip outline only. In this
        # repo's insightface 2d106 convention these 12 points, taken in index
        # order, form a SIMPLE (non-self-intersecting) closed polygon that
        # cv2.fillPoly fills as one solid region directly over the mouth.
        # This is the last shipped, known-good landmark set; range(52,72)
        # (the regression) added the inner-lip points and made the path
        # self-intersect, and the ancient [65,66,62,...,0,8,7...] indices
        # belong to a different/older landmark convention (they land on the
        # inner lip + random jaw points, so the mask never covers the mouth).
        lower_lip_order = list(range(52, 64))

        # All indices must be valid for the loaded landmark set
        if max(lower_lip_order) >= landmarks.shape[0]:
            # print(f"Warning: Landmark index out of bounds for shape {landmarks.shape[0]}.")
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        lower_lip_landmarks = landmarks[lower_lip_order].astype(np.float32)

        # Filter out potential NaN or Inf values in landmarks
        if not np.all(np.isfinite(lower_lip_landmarks)):
            # print("Warning: Non-finite values detected in lower lip landmarks.")
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        center = np.mean(lower_lip_landmarks, axis=0)
        if not np.all(np.isfinite(center)): # Check center calculation
            # print("Warning: Could not calculate valid center for mouth mask.")
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        # Drive expansion from the Mouth Mask slider so it actually responds.
        # The known-good version expanded by the now-unused mask_down_size
        # constant, which is why the slider had no effect.
        # s: 0.0 (slider ~0, tight lip outline) -> 1.0 (slider 100, mouth->chin).
        mouth_mask_size = getattr(modules.globals, "mouth_mask_size", 0.0) # 0-100 slider
        s = max(0.0, min(1.0, mouth_mask_size / 100.0))

        # Uniformly scaling a simple polygon about its centroid keeps it simple
        # (no self-intersection). x grows with expansion_factor; points below
        # centre (toward the chin) also get an extra downward stretch so high
        # slider values reach from the mouth down to the chin.
        expansion_factor = 1.0 + s * 2.0          # 1.0x -> 3.0x
        chin_bias = 1.0 + s * 2.0                  # extra downward stretch
        offsets = lower_lip_landmarks - center
        scale_y = np.where(offsets[:, 1] > 0,
                           expansion_factor * chin_bias, expansion_factor)
        expanded_landmarks = lower_lip_landmarks.copy()
        expanded_landmarks[:, 0] = center[0] + offsets[:, 0] * expansion_factor
        expanded_landmarks[:, 1] = center[1] + offsets[:, 1] * scale_y

        # Ensure landmarks are finite after adjustments
        if not np.all(np.isfinite(expanded_landmarks)):
            # print("Warning: Non-finite values detected after expanding landmarks.")
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        expanded_landmarks = expanded_landmarks.astype(np.int32)

        min_x, min_y = np.min(expanded_landmarks, axis=0)
        max_x, max_y = np.max(expanded_landmarks, axis=0)

        # Add padding *after* initial min/max calculation
        padding_ratio = 0.1 # Percentage padding
        padding_x = int((max_x - min_x) * padding_ratio)
        padding_y = int((max_y - min_y) * padding_ratio) # Use y-range for y-padding

        # Apply padding and clamp to frame boundaries
        frame_h, frame_w = frame.shape[:2]
        min_x = max(0, min_x - padding_x)
        min_y = max(0, min_y - padding_y)
        max_x = min(frame_w, max_x + padding_x)
        max_y = min(frame_h, max_y + padding_y)


        if max_x > min_x and max_y > min_y:
            # Create the mask ROI
            mask_roi_h = max_y - min_y
            mask_roi_w = max_x - min_x
            mask_roi = np.zeros((mask_roi_h, mask_roi_w), dtype=np.uint8)

            # Shift polygon coordinates relative to the ROI's top-left corner
            polygon_relative_to_roi = expanded_landmarks - [min_x, min_y]

            # Draw polygon on the ROI mask
            cv2.fillPoly(mask_roi, [polygon_relative_to_roi], 255)

            # Apply Gaussian blur (GPU-accelerated when available)
            blur_k_size = getattr(modules.globals, "mask_blur_kernel", 15) # Default 15
            blur_k_size = max(1, blur_k_size // 2 * 2 + 1) # Ensure odd
            mask_roi = gpu_gaussian_blur(mask_roi, (blur_k_size, blur_k_size), 0)

            # Place the mask ROI in the full-sized mask
            mask[min_y:max_y, min_x:max_x] = mask_roi

            # Extract the masked area from the *original* frame
            mouth_cutout = frame[min_y:max_y, min_x:max_x].copy()

            lower_lip_polygon = expanded_landmarks # Return polygon in original frame coords
            mouth_box = (min_x, min_y, max_x, max_y) # Return the calculated box
        else:
            # print("Warning: Invalid mouth mask bounding box after padding/clamping.") # Optional debug
            pass

    except IndexError as idx_e:
        # print(f"Warning: Landmark index out of bounds during mouth mask creation: {idx_e}") # Optional debug
        pass
    except Exception as e:
        print(f"Error in create_lower_mouth_mask: {e}") # Print unexpected errors
        # import traceback
        # traceback.print_exc()
        pass

    # Return values, ensuring defaults if errors occurred
    return mask, mouth_cutout, mouth_box, lower_lip_polygon


def draw_mouth_mask_visualization(
    frame: Frame, face: Face, mouth_mask_data: tuple
) -> Frame:

    # Validate inputs
    if frame is None or face is None or mouth_mask_data is None or len(mouth_mask_data) != 4:
        return frame # Return original frame if inputs are invalid

    mask, mouth_cutout, box, lower_lip_polygon = mouth_mask_data
    (min_x, min_y, max_x, max_y) = box

    # Check if polygon is valid for drawing
    if lower_lip_polygon is None or not isinstance(lower_lip_polygon, np.ndarray) or len(lower_lip_polygon) < 3:
        return frame # Cannot draw without a valid polygon

    vis_frame = frame.copy()
    height, width = vis_frame.shape[:2]

    # Ensure box coordinates are valid integers within frame bounds
    try:
        min_x, min_y = max(0, int(min_x)), max(0, int(min_y))
        max_x, max_y = min(width, int(max_x)), min(height, int(max_y))
    except ValueError:
        # print("Warning: Invalid coordinates for mask visualization box.")
        return frame

    if max_x <= min_x or max_y <= min_y:
        return frame # Invalid box

    # Draw the lower lip polygon (green outline)
    try:
         # Ensure polygon points are within frame boundaries before drawing
         safe_polygon = lower_lip_polygon.copy()
         safe_polygon[:, 0] = np.clip(safe_polygon[:, 0], 0, width - 1)
         safe_polygon[:, 1] = np.clip(safe_polygon[:, 1], 0, height - 1)
         cv2.polylines(vis_frame, [safe_polygon.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
    except Exception as e:
        print(f"Error drawing polygon for visualization: {e}") # Optional debug
        pass

    # Draw bounding box (red rectangle)
    cv2.rectangle(vis_frame, (min_x, min_y), (max_x, max_y), (0, 0, 255), 2)

    # Optional: Add labels
    label_pos_y = min_y - 10 if min_y > 20 else max_y + 15 # Adjust position based on box location
    label_pos_x = min_x
    try:
        cv2.putText(vis_frame, "Mouth Mask", (label_pos_x, label_pos_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    except Exception as e:
        # print(f"Error drawing text for visualization: {e}") # Optional debug
        pass


    return vis_frame


def apply_mouth_area(
    frame: np.ndarray,
    mouth_cutout: np.ndarray,
    mouth_box: tuple,
    face_mask: np.ndarray, # Full face mask (for blending edges)
    mouth_polygon: np.ndarray, # Specific polygon for the mouth area itself
) -> np.ndarray:

    # Basic validation
    if (frame is None or mouth_cutout is None or mouth_box is None or
        face_mask is None or mouth_polygon is None):
        # print("Warning: Invalid input (None value) to apply_mouth_area") # Optional debug
        return frame
    if (mouth_cutout.size == 0 or face_mask.size == 0 or len(mouth_polygon) < 3):
        # print("Warning: Invalid input (empty array/polygon) to apply_mouth_area") # Optional debug
        return frame

    try: # Wrap main logic in try-except
        min_x, min_y, max_x, max_y = map(int, mouth_box) # Ensure integer coords
        box_width = max_x - min_x
        box_height = max_y - min_y

        # Check box validity
        if box_width <= 0 or box_height <= 0:
            # print("Warning: Invalid mouth box dimensions in apply_mouth_area.")
            return frame

        # Define the Region of Interest (ROI) on the target frame (swapped frame)
        frame_h, frame_w = frame.shape[:2]
        # Clamp coordinates strictly within frame boundaries
        min_y, max_y = max(0, min_y), min(frame_h, max_y)
        min_x, max_x = max(0, min_x), min(frame_w, max_x)

        # Recalculate box dimensions based on clamped coords
        box_width = max_x - min_x
        box_height = max_y - min_y
        if box_width <= 0 or box_height <= 0:
            # print("Warning: ROI became invalid after clamping in apply_mouth_area.")
            return frame # ROI is invalid

        roi = frame[min_y:max_y, min_x:max_x]

        # Ensure ROI extraction was successful
        if roi.size == 0:
            # print("Warning: Extracted ROI is empty in apply_mouth_area.")
            return frame

        # Resize mouth cutout from original frame to fit the ROI size
        resized_mouth_cutout = None
        if roi.shape[:2] != mouth_cutout.shape[:2]:
             # Check if mouth_cutout has valid dimensions before resizing
             if mouth_cutout.shape[0] > 0 and mouth_cutout.shape[1] > 0:
                  resized_mouth_cutout = gpu_resize(mouth_cutout, (box_width, box_height), interpolation=cv2.INTER_LINEAR)
             else:
                 # print("Warning: mouth_cutout has invalid dimensions, cannot resize.")
                 return frame # Cannot proceed without valid cutout
        else:
             resized_mouth_cutout = mouth_cutout

        # If resize failed or original was invalid
        if resized_mouth_cutout is None or resized_mouth_cutout.size == 0:
            # print("Warning: Mouth cutout is invalid after resize attempt.")
            return frame

        # --- Mask Creation ---
        # Create a mask based on the mouth_polygon, relative to the ROI
        polygon_mask_roi = np.zeros(roi.shape[:2], dtype=np.uint8)
        adjusted_polygon = mouth_polygon - [min_x, min_y]
        cv2.fillPoly(polygon_mask_roi, [adjusted_polygon.astype(np.int32)], 255)

        # Feather the edges with Gaussian blur for smooth blending
        feather_amount = max(1, min(30, min(box_width, box_height) // 8))
        kernel_size = 2 * feather_amount + 1
        feathered_mask = cv2.GaussianBlur(polygon_mask_roi.astype(np.float32), (kernel_size, kernel_size), 0)

        # Normalize to [0.0, 1.0]
        max_val = feathered_mask.max()
        if max_val > 1e-6:
            feathered_mask = feathered_mask / max_val
        else:
            feathered_mask.fill(0.0)

        # --- Blending: paste original mouth onto swapped face ---
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            mask_3ch = feathered_mask[:, :, np.newaxis].astype(np.float32)
            inv_mask = 1.0 - mask_3ch

            # Blend: (original_mouth * mask) + (swapped_face * (1 - mask))
            blended_roi = (resized_mouth_cutout.astype(np.float32) * mask_3ch +
                           roi.astype(np.float32) * inv_mask)

            frame[min_y:max_y, min_x:max_x] = np.clip(blended_roi, 0, 255).astype(np.uint8)

    except Exception as e:
        print(f"Error applying mouth area: {e}") # Optional debug
        # import traceback
        # traceback.print_exc()
        pass # Don't crash, just return the frame as is

    return frame


def create_face_mask(face: Face, frame: Frame) -> np.ndarray:
    """Creates a feathered mask covering the whole face area based on landmarks."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return np.zeros((0, 0), dtype=np.uint8)

    mask = np.zeros(frame.shape[:2], dtype=np.uint8) # Start with uint8

    # Validate inputs
    if face is None or not hasattr(face, 'landmark_2d_106'):
        # print("Warning: Invalid face or frame for create_face_mask.")
        return mask # Return empty mask

    landmarks = face.landmark_2d_106
    if landmarks is None or not isinstance(landmarks, np.ndarray) or landmarks.shape[0] < 106:
        # print("Warning: Invalid or insufficient landmarks for face mask.")
        return mask # Return empty mask

    try: # Wrap main logic in try-except
        # Filter out non-finite landmark values
        if not np.all(np.isfinite(landmarks)):
            # print("Warning: Non-finite values detected in landmarks for face mask.")
            return mask

        landmarks_int = landmarks.astype(np.int32)

        # Use standard face outline landmarks (0-32)
        # Use standard face outline (0-32)
        face_outline = landmarks_int[0:33]

        # Estimate forehead points to ensure mask covers the whole face (including forehead)
        # This is critical for Poisson blending to work correctly on the forehead
        eyebrows = landmarks_int[33:43]
        if eyebrows.shape[0] > 0:
            chin = landmarks_int[16]
            eyebrow_center = np.mean(eyebrows, axis=0)
            
            # Vector from chin to eyebrows (upwards)
            up_vector = eyebrow_center - chin
            norm = np.linalg.norm(up_vector)
            if norm > 0:
                up_vector /= norm
                
                # Extend upwards by 1.0 of the chin-to-eyebrow distance (aggressive coverage)
                # This ensures the mask covers the entire forehead for proper blending
                forehead_offset = up_vector * (norm * 1.0)
                
                # Shift eyebrows up to create forehead points
                forehead_points = eyebrows + forehead_offset
                
                # Expand the top points slightly outwards to cover forehead corners
                # Calculate the center of the new top points
                top_center = np.mean(forehead_points, axis=0)
                
                # Expand outwards by 20%
                forehead_points = (forehead_points - top_center) * 1.2 + top_center
                
                # Combine outline and forehead points
                face_outline = np.concatenate((face_outline, forehead_points.astype(np.int32)), axis=0)

        # Calculate convex hull of these points
        # Use try-except as convexHull can fail on degenerate input
        try:
             hull = cv2.convexHull(face_outline.astype(np.float32)) # Use float for accuracy
             if hull is None or len(hull) < 3:
                 # print("Warning: Convex hull calculation failed or returned too few points.")
                 # Fallback: use bounding box of landmarks? Or just return empty mask?
                 return mask

             # Draw the filled convex hull on the mask
             cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)
        except Exception as hull_e:
             print(f"Error creating convex hull for face mask: {hull_e}")
             return mask # Return empty mask on error


        # Apply Gaussian blur to feather the mask edges (GPU-accelerated when available)
        blur_k_size = getattr(modules.globals, "face_mask_blur", 31) # Default 31
        blur_k_size = max(1, blur_k_size // 2 * 2 + 1) # Ensure odd and positive
        mask = gpu_gaussian_blur(mask, (blur_k_size, blur_k_size), 0)

        # --- Optional: Return float mask for apply_mouth_area ---
        # mask = mask.astype(float) / 255.0
        # ---

    except IndexError:
        # print("Warning: Landmark index out of bounds for face mask.") # Optional debug
        pass
    except Exception as e:
        print(f"Error creating face mask: {e}") # Print unexpected errors
        # import traceback
        # traceback.print_exc()
        pass

    return mask # Return uint8 mask


def apply_color_transfer(source, target):
    """
    Apply color transfer using LAB color space. Handles potential division by zero and ensures output is uint8.
    """
    # Input validation
    if source is None or target is None or source.size == 0 or target.size == 0:
        # print("Warning: Invalid input to apply_color_transfer.")
        return source # Return original source if invalid input

    # Ensure images are 3-channel BGR uint8
    if len(source.shape) != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        # print("Warning: Source image for color transfer is not uint8 BGR.")
        # Attempt conversion if possible, otherwise return original
        try:
            if len(source.shape) == 2: # Grayscale
                source = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
            source = np.clip(source, 0, 255).astype(np.uint8)
            if len(source.shape) != 3 or source.shape[2] != 3:
                raise ValueError("Conversion failed")
        except Exception:
            return source
    if len(target.shape) != 3 or target.shape[2] != 3 or target.dtype != np.uint8:
        # print("Warning: Target image for color transfer is not uint8 BGR.")
        try:
            if len(target.shape) == 2: # Grayscale
                target = cv2.cvtColor(target, cv2.COLOR_GRAY2BGR)
            target = np.clip(target, 0, 255).astype(np.uint8)
            if len(target.shape) != 3 or target.shape[2] != 3:
                raise ValueError("Conversion failed")
        except Exception:
             return source # Return original source if target invalid

    result_bgr = source # Default to original source in case of errors

    try:
        # Convert to float32 [0, 1] range for LAB conversion
        source_float = source.astype(np.float32) / 255.0
        target_float = target.astype(np.float32) / 255.0

        source_lab = cv2.cvtColor(source_float, cv2.COLOR_BGR2LAB)
        target_lab = cv2.cvtColor(target_float, cv2.COLOR_BGR2LAB)

        # Compute statistics
        source_mean, source_std = cv2.meanStdDev(source_lab)
        target_mean, target_std = cv2.meanStdDev(target_lab)

        # Reshape for broadcasting
        source_mean = source_mean.reshape((1, 1, 3))
        source_std = source_std.reshape((1, 1, 3))
        target_mean = target_mean.reshape((1, 1, 3))
        target_std = target_std.reshape((1, 1, 3))

        # Avoid division by zero or very small std deviations (add epsilon)
        epsilon = 1e-6
        source_std = np.maximum(source_std, epsilon)
        # target_std = np.maximum(target_std, epsilon) # Target std can be small

        # Perform color transfer in LAB space
        result_lab = (source_lab - source_mean) * (target_std / source_std) + target_mean

        # --- No explicit clipping needed in LAB space typically ---
        # Clipping is handled implicitly by the conversion back to BGR and then to uint8

        # Convert back to BGR float [0, 1]
        result_bgr_float = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)

        # Clip final BGR values to [0, 1] range before scaling to [0, 255]
        result_bgr_float = np.clip(result_bgr_float, 0.0, 1.0)

        # Convert back to uint8 [0, 255]
        result_bgr = (result_bgr_float * 255.0).astype("uint8")

    except cv2.error as e:
         # print(f"OpenCV error during color transfer: {e}. Returning original source.") # Optional debug
         return source # Return original source if conversion fails
    except Exception as e:
         # print(f"Unexpected color transfer error: {e}. Returning original source.") # Optional debug
         # import traceback
         # traceback.print_exc()
         return source

    return result_bgr
