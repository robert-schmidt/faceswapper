# faceswapper

![tests](https://github.com/robert-schmidt/faceswapper/actions/workflows/tests.yml/badge.svg)

Real-time face swap for your webcam.

This is a modified copy of **[hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)**. The app itself is their work; please star and support the original. This copy adds four things:

- **Occlusion mask.** When a hand, cup, phone or microphone passes in front of your face, it stays in front. In the original, the swapped face gets painted over it.
- **Virtual camera.** One switch makes the swapped video show up as a webcam called "OBS Virtual Camera" in Zoom, Meet, Teams, Discord and so on.
- **Adapts to your computer.** At start it times the mask model on your hardware and adds a second model only if your graphics card is fast enough. It also prints which hardware really runs the swap, so a graphics card that silently is not being used gets noticed.
- **Sharper face.** It uses HyperSwap, a newer swap model that draws the face at 256 pixels instead of 128, whenever it runs about as fast as the original model on your computer (it does on an M2 Max: 32 against 30 ms). Eyes and skin stay sharp, even close to the camera.

> **Use it responsibly.** Only use a face you have permission to use, say clearly that the video is a face swap, and never use it to deceive or impersonate anyone. You are responsible for what you do with it.

## 1. Install

### Mac (Apple Silicon: M1 or newer)

You need [Homebrew](https://brew.sh). Open **Terminal** and paste:

```bash
brew install python@3.14 git ffmpeg
brew install --cask obs

git clone https://github.com/robert-schmidt/faceswapper.git
cd faceswapper
python3.14 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

One time only, so the virtual camera exists: open **OBS**, click **Start Virtual Camera**, allow it if macOS asks, click **Stop Virtual Camera**, quit OBS.

### Windows (10 or 11)

1. Open **PowerShell** and paste this. It installs Python 3.12, Git, ffmpeg, OBS (it provides the virtual camera) and the C++ Build Tools (needed to build insightface). The last one takes a few minutes.

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
winget install -e --id Gyan.FFmpeg
winget install -e --id OBSProject.OBSStudio
winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

2. Close PowerShell and open a new one, so it finds the programs you just installed. Paste:

```powershell
git clone https://github.com/robert-schmidt/faceswapper.git
cd faceswapper
py -3.12 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
```

3. **NVIDIA graphics card** (strongly recommended, it is slow without one): update the [NVIDIA driver](https://www.nvidia.com/Download/index.aspx), then, still in the `faceswapper` folder:

```powershell
venv\Scripts\python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.26.0"
```

It downloads the CUDA 12 and cuDNN 9 files the swap needs (about 1.8 GB), so you do not install the CUDA Toolkit, cuDNN or PyTorch yourself. Do not follow the CUDA steps in the original's README: they name cuDNN 8.9.7, which this version of ONNX Runtime cannot use, so the swap runs on the processor instead.

## 2. Start it

Mac:

```bash
cd faceswapper
source venv/bin/activate
python run.py --execution-provider coreml
```

Windows with an NVIDIA card:

```powershell
cd faceswapper
venv\Scripts\python run.py --execution-provider cuda
```

or double-click `run-cuda.bat` in the `faceswapper` folder.

Windows without an NVIDIA card: `venv\Scripts\python run.py` (works, but slowly).

The models load before the window opens, which takes up to a minute; the first start also downloads them, about 1.5 GB. Wait for the window to appear.

## 3. Use it as your webcam

1. Click **Select a face** and pick a clear, front-facing photo.
2. Turn on **Virtual camera**. Leave **Occlusion Mask** on.
3. Choose your camera, set Resolution to **1280 x 720**, click **Live**. If macOS asks for camera access, allow it and click Live again.
4. In Zoom, Meet, Teams or Discord, pick the camera named **OBS Virtual Camera**.

Keep the "Live Preview" window open while you use it (minimised is fine).

## How fast is it?

| Computer | Speed with the occlusion mask on |
| --- | --- |
| MacBook Pro, M2 Max (measured) | about 21 frames per second at 1280 x 720 |
| Windows or Linux PC, NVIDIA card | not measured yet, see below |
| PC without a graphics card (cloud test machines, measured) | about 1 frame per second: fine for photos and video files, not for live |

When Live starts, the status line shows which swap model runs on which hardware and how the mask does, for example `Face swap model: hyperswap_1a_256 on CoreMLExecutionProvider (32 ms per pass; inswapper_128 31 ms). | Occlusion mask: xseg_2 (5.9 ms per pass)`. Please include that line when you report a problem. If one pass takes under 4 ms, the app adds a second model (`xseg_2 + xseg_3`) for cleaner edges.

**What has been tested:** everything above on a Mac (M2 Max) with a real camera. On every change, automated tests and a real face swap also run on Windows, Linux and macOS machines without a graphics card. **It has not been run on a real NVIDIA card yet**, so if something is off there, please open an issue.

## If something goes wrong

- **Windows: `pip install` stops at insightface with "Microsoft Visual C++ 14.0 or greater is required"**: the Build Tools did not finish installing. Run the last `winget` line again, open a new PowerShell window, and repeat the `pip install` line. If it still stops there: open **Visual Studio Installer** from the Start menu, click **Modify** next to Build Tools 2022, tick **Desktop development with C++**, click **Modify**, wait for it to finish, then repeat the `pip install` line in a new PowerShell window.
- **Windows: "ffmpeg is not installed" or "git is not recognized"**: open a new PowerShell window; the one used for `winget` does not see the new programs.
- **"Virtual camera unavailable"**: OBS is not installed, the one-time step above was skipped, or OBS is running its own virtual camera. Fix that, then switch **Virtual camera** off and on.
- **The face is not swapped while my hand covers it completely**: expected. Whatever part of the face is visible stays swapped, and the rest comes back as soon as it is visible.
- **Hair hanging over my face gets a face painted on it**: start with a different mask model. Mac: `DLC_OCCLUDER=xseg_1,xseg_2 python run.py --execution-provider coreml`. Windows: run `$env:DLC_OCCLUDER="xseg_1,xseg_2"` first.
- **Too slow**: first check which hardware is in use. The first line in the terminal window names it after `accelerator:`; `CPU (no NVIDIA driver found ...)` means the NVIDIA driver is missing, so install it (step 3 under Install). When Live starts, the status line names it too (`on CUDAExecutionProvider` on an NVIDIA card, `on CoreMLExecutionProvider` on a Mac), and before the window opens the terminal prints `Face swapper model loaded successfully (CoreMLExecutionProvider)` on a Mac or `(CUDAExecutionProvider)` on an NVIDIA card when the graphics hardware runs the swap. If it prints `... did not start, so the face swap runs on the CPU`, the graphics hardware is not being used: on a PC with an NVIDIA card, redo the NVIDIA step under Install. If the hardware is right and it is still slow, turn off **Occlusion Mask** or the **Face Enhancer**, or turn on **Async swap**.
- **I prefer how the old version looked, or the face looks blurry**: pick a model under **Swap model**. It switches while Live runs (the preview pauses a few seconds while the model loads) and is remembered; a model you have not used before is downloaded first (400 to 560 MB). **Auto** picks `hyperswap_1a_256` when your hardware runs it about as fast as `inswapper_128`, the model the original app used, and `inswapper_128` otherwise. The status line shows which one runs when Live starts. `hyperswap_1a_256` draws the face at 256 pixels. `inswapper_128` draws it at 128 and the app stretches it over yours, so the closer you sit, the softer it gets; the app then sharpens it a little (`DLC_SWAP_SHARPEN=1.5` for more, `0` for none; on a grainy camera `0` looks cleaner). `hyperswap_1b_256` is the same size with a different look. AlphaFace gave the most natural close-ups in our tests but is about 6 times slower (197 ms per face on the M2 Max), so it suits fast graphics cards. For really sharp eyes on the old model, pick **GPEN-256** under **Face Enhancer** (about 80 ms more per frame on the M2 Max).

## What is different from the original

- `modules/processors/frame/face_swapper.py`: the occlusion mask (XSeg models; the downloaded files are checked against known fingerprints before use) and the choice of models by measured speed; on a Mac and on a plain processor the mask is computed while the swap model runs; the 256-pixel swap models (HyperSwap, AlphaFace) and the timed choice between them and inswapper_128; the 128-pixel face is sharpened a little; when the swap model loads, the app says which hardware really runs it.
- `modules/processors/frame/face_enhancer.py` and `_onnx_enhancer.py`: the face enhancers respect the mask too.
- `modules/ui.py`: the **Occlusion Mask** and **Virtual camera** switches; the swap is held for up to 2 seconds while a hand hides the face from the detector.
- `modules/onnx_optimize.py`: a model rewrite that makes the mask about four times faster on Apple Silicon.
- `tests/`: tests for all of the above.

Everything else, including image and video mode, works as in the [original README](https://github.com/hacksider/Deep-Live-Cam#readme).

## Donate

If you find any of my work useful, consider donating:

- SOL: `E8tLUC1RhBpRoF1we4onS5MkmpDQVVRvrqbE6Pyhufon`
- EVMs: `0x8F06CE722d269567EbaEe6eA4fECE247534587A7`
- BTC: `bc1q0jcp0e4muy53xlaxhz6pszgp8a9jpj6cmd95qh`
- XMR: `42dAQ4wvXHSJcT849sstmVMmp5vPWFbL7PdGvv1WGFiUfmnf78AXpVwbg3X4yZ2xc38QsxJrnniMSKMSJkd1STeLGrssaJs`

## Credits and license

- The app: [hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) and its contributors. Same license here: AGPL-3.0, see `LICENSE`.
- Occlusion models: XSeg from [DeepFaceLab](https://github.com/iperov/DeepFaceLab), in the ONNX versions published by [FaceFusion](https://github.com/facefusion/facefusion-assets). They are downloaded on first start, not stored in this repository.
- Face models: [insightface](https://github.com/deepinsight/insightface), for non-commercial research use only.
- Swap models HyperSwap (FaceFusion Labs, ResearchRAIL licence: research use) and AlphaFace ([paper](https://arxiv.org/abs/2601.16429), marked non-commercial), in the ONNX versions published by [FaceFusion](https://github.com/facefusion/facefusion-assets). HyperSwap 1a is downloaded on first start, the others only when you pick them under **Swap model**; none is stored in this repository.
