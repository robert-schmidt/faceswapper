# faceswapper

![tests](https://github.com/robert-schmidt/faceswapper/actions/workflows/tests.yml/badge.svg)

Real-time face swap for your webcam.

This is a modified copy of **[hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)**. The app itself is their work; please star and support the original. This copy adds five things:

- **Occlusion mask.** When a hand, cup, phone or microphone passes in front of your face, it stays in front. In the original, the swapped face gets painted over it.
- **Virtual camera.** One switch makes the swapped video show up as a webcam called "OBS Virtual Camera" in Zoom, Meet, Teams, Discord and so on.
- **Adapts to your computer.** At start it times the mask model on your hardware and adds a second model only if your graphics card is fast enough. It also prints which hardware really runs the swap, so a graphics card that silently is not being used gets noticed.
- **More from the original model.** It keeps the original swap model, inswapper_128, which testers preferred to newer ones, and gets more out of it. Where the hardware is fast enough (a graphics card or Apple Silicon, not a plain processor), close faces in photos and videos are drawn at 256 pixels instead of 128; Live does that too where one model pass takes under 4 ms, which needs a fast graphics card. With the occlusion mask on, the whole face is swapped up to its edge, including jaw and cheeks. The swapped face takes the colour of the light in your video. In local tests the swapped face looked more like the source person on every head angle (ArcFace similarity 0.67 to 0.74 on faces turned 25 degrees or more).
- **Several photos of the person.** Pick a front photo and one or two turned to the side: the app averages them into one face, which looked more like the person than any single photo (0.60 to 0.74 against other pictures of them).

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

The models load before the window opens, which takes up to a minute; the first start also downloads them, about 1 GB. Wait for the window to appear.

## 3. Use it as your webcam

1. Click **Select a face** and pick a clear, front-facing photo. For a closer likeness, select two or three photos of the same person at once (front, turned left, turned right; hold Cmd or Ctrl to pick several): their faces are averaged.
2. Turn on **Virtual camera**. Leave **Occlusion Mask** on.
3. Choose your camera, set Resolution to **1280 x 720**, click **Live**. If macOS asks for camera access, allow it and click Live again.
4. In Zoom, Meet, Teams or Discord, pick the camera named **OBS Virtual Camera**.

Keep the "Live Preview" window open while you use it (minimised is fine).

## How fast is it?

| Computer | Speed with the occlusion mask on |
| --- | --- |
| MacBook Pro, M2 Max (measured) | about 20 frames per second at 1280 x 720 |
| Windows or Linux PC, NVIDIA card | not measured yet, see below |
| PC without a graphics card (cloud test machines, measured) | about 1 frame per second: fine for photos and video files, not for live |

When Live starts, the status line shows which swap model runs on which hardware and how the mask does, for example `Face swap model: inswapper_128 on CoreMLExecutionProvider (31 ms per pass). | Occlusion mask: xseg_2 (6.2 ms per pass)`. Please include that line when you report a problem. If one pass takes under 4 ms, the app adds a second model (`xseg_2 + xseg_3`) for cleaner edges.

**What has been tested:** everything above on a Mac (M2 Max) with a real camera. On every change, automated tests and a real face swap also run on Windows, Linux and macOS machines without a graphics card. **It has not been run on a real NVIDIA card yet**, so if something is off there, please open an issue.

## If something goes wrong

- **Windows: `pip install` stops at insightface with "Microsoft Visual C++ 14.0 or greater is required"**: the Build Tools did not finish installing. Run the last `winget` line again, open a new PowerShell window, and repeat the `pip install` line. If it still stops there: open **Visual Studio Installer** from the Start menu, click **Modify** next to Build Tools 2022, tick **Desktop development with C++**, click **Modify**, wait for it to finish, then repeat the `pip install` line in a new PowerShell window.
- **Windows: "ffmpeg is not installed" or "git is not recognized"**: open a new PowerShell window; the one used for `winget` does not see the new programs.
- **"Virtual camera unavailable"**: OBS is not installed, the one-time step above was skipped, or OBS is running its own virtual camera. Fix that, then switch **Virtual camera** off and on.
- **The face is not swapped while my hand covers it completely**: expected. Whatever part of the face is visible stays swapped, and the rest comes back as soon as it is visible.
- **Hair hanging over my face gets a face painted on it**: start with a different mask model. Mac: `DLC_OCCLUDER=xseg_1,xseg_2 python run.py --execution-provider coreml`. Windows: run `$env:DLC_OCCLUDER="xseg_1,xseg_2"` first.
- **Too slow**: first check which hardware is in use. The first line in the terminal window names it after `accelerator:`; `CPU (no NVIDIA driver found ...)` means the NVIDIA driver is missing, so install it (step 3 under Install). When Live starts, the status line names it too (`on CUDAExecutionProvider` on an NVIDIA card, `on CoreMLExecutionProvider` on a Mac), and before the window opens the terminal prints `Face swapper model loaded successfully (CoreMLExecutionProvider)` on a Mac or `(CUDAExecutionProvider)` on an NVIDIA card when the graphics hardware runs the swap. If it prints `... did not start, so the face swap runs on the CPU`, the graphics hardware is not being used: on a PC with an NVIDIA card, redo the NVIDIA step under Install. If the hardware is right and it is still slow, turn off **Occlusion Mask** or the **Face Enhancer**, or turn on **Async swap**.
- **The face looks soft or grainy close to the camera**: `inswapper_128` (the default, the model the original app used) draws the face at 128 pixels. For photos and videos the app draws a face at 256 pixels instead once its square (the face plus a margin) spans more than about 150 pixels of the picture, where one pass of the model takes under 100 ms (the status line shows the time when Live starts). It runs the model 4 times on interleaved pixels: each close face takes about 3.5 times as long to swap, and our test video took about twice as long on an M2 Max. In Live it does that only where one pass takes under 4 ms (a fast graphics card; on an M2 Max it takes about 30 ms), and not for a single face with **Async swap** on; elsewhere the 128-pixel face is stretched and sharpened a little (`DLC_SWAP_SHARPEN=1` for more, `0` for none). `DLC_SWAP_BOOST=0` turns the 256-pixel drawing off; `DLC_SWAP_BOOST=1` uses it however slow the hardware is, Live included (except a single face with Async swap on). For sharper eyes in Live, pick **GPEN-256** under **Face Enhancer** (about 80 ms more per frame on the M2 Max).
- **The swapped face has a different colour from the rest of the picture, or I want the source person's skin tone**: the app shifts the swapped face to the colour of the face it covers, because the model tints it with the light of the source photo. `DLC_COLOR_MATCH=0` turns that off.
- **I want to try the newer swap models**: pick one under **Swap model**. It switches while Live runs (the preview pauses a few seconds while the model loads) and is remembered; a model you have not used before is downloaded first (400 to 560 MB). `hyperswap_1a_256` and `hyperswap_1b_256` draw the face at 256 pixels and look different from the original. AlphaFace gave the most natural close-ups in our tests but is about 6 times slower (197 ms per face on the M2 Max), so it suits fast graphics cards. **Auto** is `inswapper_128`.

## What is different from the original

- `modules/processors/frame/face_swapper.py`: the occlusion mask (XSeg models; the downloaded files are checked against known fingerprints before use) and the choice of models by measured speed; on a Mac and on a plain processor the mask is computed while the swap model runs; inswapper_128 drawn at 256 pixels where the hardware is fast enough, pasted up to the face's edge and colour-matched; the 256-pixel swap models (HyperSwap, AlphaFace) under **Swap model**; when the swap model loads, the app says which hardware really runs it.
- `modules/face_analyser.py`: several source photos of one person averaged into one face.
- `modules/processors/frame/face_enhancer.py` and `_onnx_enhancer.py`: the face enhancers respect the mask too.
- `modules/ui.py`: the **Occlusion Mask** and **Virtual camera** switches; several source photos in **Select a face**; the swap is held for up to 2 seconds while a hand hides the face from the detector.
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
- Swap models HyperSwap (FaceFusion Labs, ResearchRAIL licence: research use) and AlphaFace ([paper](https://arxiv.org/abs/2601.16429), marked non-commercial), in the ONNX versions published by [FaceFusion](https://github.com/facefusion/facefusion-assets). They are downloaded only when you pick them under **Swap model**; none is stored in this repository.
