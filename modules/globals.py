# --- START OF FILE globals.py ---

import os
from typing import List, Dict, Any

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, "workflow")

# Canonical media extensions, defined once so the file dialogs and
# has_image_extension never drift. GIF is intentionally excluded: OpenCV's
# cv2.imread/imwrite (the only image I/O this app uses) cannot decode or
# encode GIF on 4.10 or 4.11, so offering it would silently fail. WEBP works
# via the libwebp bundled with opencv-python.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mkv")

# Face Mapping Data
source_target_map: List[Dict[str, Any]] = [] # Stores detailed map for image/video processing
simple_map: Dict[str, Any] = {}             # Stores simplified map (embeddings/faces) for live/simple mode

# Paths
source_path: str | None = None
# Every photo picked as the source, source_path first. Several photos of one
# person give one averaged face (face_analyser.get_source_face). Ignored once
# source_path no longer is its first entry, so code that sets only source_path
# keeps working.
source_paths: List[str] = []
target_path: str | None = None
output_path: str | None = None

# Processing Options
frame_processors: List[str] = []
keep_fps: bool = True
keep_audio: bool = True
keep_frames: bool = False
many_faces: bool = False         # Process all detected faces with default source
map_faces: bool = False          # Use source_target_map or simple_map for specific swaps
poisson_blend: bool = False      # Enable Poisson Blending for smoother face swaps
color_correction: bool = False   # Enable color correction (implementation specific)
nsfw_filter: bool = False

# Video Output Options
video_encoder: str | None = None
video_quality: int | None = None # Typically a CRF value or bitrate

# Live Mode Options
live_mirror: bool = False
live_resizable: bool = True
camera_input_combobox: Any | None = None # Placeholder for UI element if needed
camera_name: str = ""            # The camera last picked in the window, picked again at the next start
show_more: bool = False          # The window's "More options" panel is open
webcam_preview_running: bool = False
show_fps: bool = False
# Smooth mode: run the swap model off the live loop (see AsyncLiveSwapper).
# "auto" does it only where the swap model is too slow to keep up (face_swapper.live_needs_smooth).
live_async_swap: bool | str = "auto"  # True, False or "auto"
cloud_model: str = ""            # "" = the swap is made on this computer; else a name in modules.cloud.MODELS
cloud_minutes: int = 10          # a cloud session stops by itself after this long (modules.cloud.MINUTES)
virtual_camera: bool = False     # Also send live frames to a system virtual camera (pyvirtualcam)

# Choices the app made for this machine from a speed it measured, kept so the
# picture does not change from one start to the next (face_swapper._kept).
tuned: Dict[str, Any] = {}

# System Configuration
max_memory: int | None = None        # Memory limit in GB? (Needs clarification)
execution_providers: List[str] = []  # e.g., ['CUDAExecutionProvider', 'CPUExecutionProvider']
execution_threads: int | None = None # Number of threads for CPU execution
headless: bool | None = None         # Run without UI?
engine: bool = False                 # Run as the desktop app's engine (modules.engine): the window, without a screen
log_level: str = "error"             # Logging level (e.g., 'debug', 'info', 'warning', 'error')

# Face Processor UI Toggles (Example)
fp_ui: Dict[str, bool] = {"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False}

# Face Swapper Specific Options
face_swapper_enabled: bool = True # General toggle for the swapper processor
opacity: float = 1.0              # Blend factor for the swapped face (0.0-1.0)
sharpness: float = 0.0            # Sharpness enhancement for swapped face (0.0-1.0+)

# Mouth Mask Options
mouth_mask: bool = False           # Enable mouth area masking/pasting
swap_model: str = "auto"  # the Swap model menu: "auto" or a name in face_swapper.SWAP_MODEL_CHOICES
show_mouth_mask_box: bool = False  # Visualize the mouth mask area (for debugging)
mask_feather_ratio: int = 12       # Denominator for feathering calculation (higher = smaller feather)
mask_down_size: float = 0.1        # Expansion factor for lower lip mask (relative)
mask_size: float = 1.0             # Expansion factor for upper lip mask (relative)
mouth_mask_size: float = 0.0       # Mouth mask size (0-100; 0=off, 100=mouth to chin)

# Occlusion mask: keep hands/objects that are in front of the face on top of
# the swap (segmentation model run on the aligned crop, see face_swapper).
occlusion_mask: bool = True

# --- START: Added for Frame Interpolation ---
enable_interpolation: bool = True # Toggle temporal smoothing
interpolation_weight: float = 0  # Blend weight for current frame (0.0-1.0). Lower=smoother.
# --- END: Added for Frame Interpolation ---

# Face detection resolution (160, 320, or 640).
# Lower = faster detection, fewer FLOPs, less accurate at distance.
# Changes require face analyser re-init (handled in UI by clearing FACE_ANALYSER).
# DEFAULT_DET_SIZE is the single source of truth for the default — UI,
# face_analyser, and CLI all reference it so they can't drift apart.
DEFAULT_DET_SIZE: int = 640
det_size: int = DEFAULT_DET_SIZE

# Webcam capture resolution requested via cv2.CAP_PROP_FRAME_WIDTH/HEIGHT.
# Camera may negotiate to its nearest supported size — actual size is
# printed in console as "[VideoCapturer] WxH @ FPS".
# Default 1280x720: what video calls show and what the README set by hand
# before; the camera is asked for MJPG, so USB 2.0 carries it. The window
# offers 640x480 for a machine where that stutters.
capture_resolution: tuple = (1280, 720)

# --- END OF FILE globals.py ---

import threading
dml_lock = threading.Lock()
