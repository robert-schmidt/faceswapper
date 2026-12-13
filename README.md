# faceswapper

![tests](https://github.com/robert-schmidt/faceswapper/actions/workflows/tests.yml/badge.svg)

Real-time face swap for your webcam.

This is a modified copy of **[hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam)**. The app itself is their work; please star and support the original. This copy adds eight things:

- **Three steps, nothing to choose.** Choose a face photo, pick your camera, click **Start webcam**. Every other option is behind **More options**, already on its recommended setting, with a line under it saying what it does.
- **The swap stays on the face.** The original looks for the face every few frames and paints the swap where the face was in between, so on a moving head it trailed behind (on a slow computer by up to a second). Here the face is looked for by the camera's clock, and carried forward along its movement in between. Where the swap model is slow, the picture no longer waits for it (**Smooth mode**, automatic). Measured on an M2 Max with a head moving across the picture (eyes 140 pixels apart): the swap was off by 9 pixels on average and 36 at worst before, 3 and 7 now. With the swap model made six times slower to stand in for a slow graphics card: 36 and 122 before, 2 and 8 now, at 30 pictures a second instead of 5. With the face search slowed as well, as on a computer without a graphics card: 50 and 167 before, 2 and 4 now, at 7 pictures a second instead of 4. These slow cases are a fast computer slowed down; a real slow computer has not been measured yet.
- **Occlusion mask.** When a hand, cup, phone or microphone passes in front of your face, it stays in front. In the original, the swapped face gets painted over it.
- **Virtual camera.** One switch makes the swapped video show up as a webcam called "OBS Virtual Camera" in Zoom, Meet, Teams, Discord and so on.
- **Adapts to your computer.** The first time, it times the mask model on your hardware and adds a second model only if your graphics card is fast enough; it keeps to that choice afterwards. It also prints which hardware really runs the swap, so a graphics card that silently is not being used gets noticed.
- **More from the original model.** It keeps the original swap model, inswapper_128, which testers preferred to newer ones, and gets more out of it. Where the hardware is fast enough (a graphics card or Apple Silicon, not a plain processor), close faces in photos and videos are drawn at 256 pixels instead of 128; live video does that too where one model pass takes under 4 ms, which needs a fast graphics card. With the occlusion mask on, the whole face is swapped up to its edge, including jaw and cheeks. The swapped face takes the colour of the light in your video. In local tests the swapped face looked more like the source person on every head angle (ArcFace similarity 0.67 to 0.74 on faces turned 25 degrees or more).
- **A cloud model, if you want one (optional, paid, off by default).** The swap on your computer changes the face. Under **More options** you can pick a cloud model that replaces the whole person instead, the way Decart's Lucy does, paid by the minute from your own account at [Reactor](https://reactor.inc). See [Cloud model](#cloud-model-the-whole-person-optional-paid). It is built and tested against Reactor's client, but we have not yet run it with a real account.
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

1. Click **1. Choose face photo** and pick a clear, front-facing photo. For a closer likeness, select two or three photos of the same person at once (front, turned left, turned right; hold Cmd or Ctrl to pick several): their faces are averaged.
2. Pick your camera under **2. Camera**, and switch on **Show it in Zoom, Meet, Teams**.
3. Click **3. Start webcam**. If macOS asks for camera access, allow it and click again.
4. In Zoom, Meet, Teams or Discord, pick the camera named **OBS Virtual Camera**.

Keep the "Live Preview" window open while you use it (minimised is fine). The photo, the camera and the switch are remembered, so next time it is one click on **3. Start webcam**.

### What should I select under More options?

Nothing. Every option there is already on the setting that works best for most people, and the app picks the rest for your computer the first time the webcam starts and keeps to it, so the picture does not change from one start to the next. If you changed something and want it back, click **Back to recommended settings**. Options you set in an older version are kept; the button then reads **More options (some are changed from the recommended settings)**, and the same click puts them back.

| Option | Leave it on | What it does |
| --- | --- | --- |
| Keep hands and objects in front of the face | on | A hand, cup or microphone in front of your face stays visible. |
| Swap everyone in the picture | off | On: every face the camera sees gets the new face. |
| A different face for each person | off | You choose a face photo for each person. Slower. |
| Mirror the picture | off | Flips the picture left to right. |
| Show speed | off | Shows pictures per second on the preview. Handy when you report a problem. |
| Softer face edge (slower) | off | Blends the edge of the new face into the skin. |
| Smooth mode | Automatic | For a slow computer: the picture keeps the camera's pace while mouth and eyes follow a moment behind. Automatic turns it on only where the swap model is too slow to redraw the face for every picture (one pass over 45 ms, which is under about 15 pictures a second). |
| Picture size | 1280 x 720 | What is asked from the camera. Pick 640 x 480 if the video stutters. |
| Face model | Auto | Auto is inswapper_128, the original. The others draw the face differently. |
| Extra face detail | None | Redraws the face with more detail; much slower in live video. |
| Face search size | 640 x 640 | Smaller is a little faster but loses faces further from the camera. |
| Swap strength, Extra sharpening, Show my real mouth | as they are | Fine tuning; these three go back to their start values every time the app starts. |

The rest of that panel swaps a face in a photo or video file instead of the webcam.

### Cloud model: the whole person (optional, paid)

A tester asked why this app cannot work like Lucy 2.6. Lucy does not swap a face: a large model in a data centre redraws the whole person (face, hair, body, usually the clothes) from one photo. No home computer runs such a model at live speed, so it can only be rented by the minute. That is what this option does, and why it is off unless you choose it.

**What we use and why.** Lucy itself was not open to us: signing up at Decart did not work in December 2026, fal.ai stops hosting it on 27 December 2026, and the model fal names as its replacement (Eden Live) restyles the whole picture and takes no photo of a person. [Reactor](https://reactor.inc) rents two models that do Lucy's job and has a client this app can use directly:

| Model | What it does | Price | Notes |
| --- | --- | --- | --- |
| XMAX X2.1 | Replaces the person with the one in your photo, following a written instruction the app sends | about $0.10 a minute ($6.12 an hour) | Delay and picture size are not published for this version |
| Vidu S2-Editing | Replaces the person with the one in your photo | about $0.42 a minute ($25.20 an hour) | 952 x 544 picture; no delay is published for this version (its maker gives about 2.3 seconds for its newer one) |

Prices are Reactor's on 13 December 2026 and are fixed in the app (`modules/cloud.py`); check [Reactor's price list](https://api.reactor.inc/pricing) if in doubt.

**To use it:**

1. In the `faceswapper` folder, install Reactor's client and a library for your computer's keychain, then start the app again. On a Mac: `venv/bin/python -m pip install -r requirements-cloud.txt`. On Windows: `venv\Scripts\python -m pip install -r requirements-cloud.txt`.
2. **More options**, **Cloud model**: pick a model under **Where the swap is made**.
3. Click **Get a key**. It opens Reactor in your browser: create an account or sign in, click your user icon, open **API Keys**, create a key, paste it into the box and click **Check and save**. The check is free. The key is kept in your computer's keychain (Keychain on a Mac, Credential Manager on Windows), never in the app's folder. You can also set it as `REACTOR_API_KEY` before starting the app; the app then uses that one and takes none in the window.
4. Choose a face photo and click **3. Start webcam**. The button shows the price while a cloud model is chosen.

**What it costs and how it is kept in check.** You pay Reactor from your own account for every second from the moment it has a machine ready for you, a few seconds before the first picture, until you close the preview window, also while nothing moves. Waiting for a machine is free. The window says when the paying starts, shows the running cost every 15 seconds and the total at the end. **Stop by itself after** (10 minutes unless you change it) ends the session for you, Reactor is told the same limit and ends it on its side too, and if the app crashes Reactor ends the session after 30 seconds (those are paid). To go back, pick **On this computer** or click **Back to recommended settings**: either one also ends a cloud session that is running.

**Limits, plainly:**

- Your camera video and your first face photo are sent to Reactor while it is on. The photo goes as a fresh copy: turned upright, without its file name or what the camera wrote into the file. Nothing is sent when the swap is made on this computer.
- The picture in a video call keeps the model's own shape: fitted into the size you chose, with dark edges where it does not fill it.
- It replaces the whole person, not just the face, so it will not look like the local swap, and there is a delay.
- Reactor checks photos and instructions and ends a session that breaks [its rules](https://www.reactor.inc/legal/acceptable-use), which forbid impersonating a person without their consent. The same goes here as for the rest of this app: only a face you have permission to use.
- The mask, the sliders, Smooth mode, **Show speed** and the switches for several people do not apply to it.
- No sound is sent or changed.
- **Not yet run with a real account.** It is written against Reactor's published client and documentation and tested with a stand-in for their service (what is sent, that a session is always ended, where the key is kept). How good the likeness is, and the real delay, we do not know yet. If you try it, please tell us what you see.

## 4. Update it

In the `faceswapper` folder:

```
git pull
```

then start it as usual. Your settings, face photo and camera are kept (they are in `switch_states.json` in that folder). Only if it then stops with `No module named ...`, repeat the `pip install -r requirements.txt` line from Install. The window's title shows the version you are running, for example `faceswapper 2026.12 (2026-12-12 1a2b3c4)`.

An update does not change how the swapped face is drawn (the model, the mask, the colour) unless **What changed** below says so.

### What changed

- **2026.12**: the window is three steps, with everything else under **More options**. The face is drawn the same; it now stays on a moving head, and a slow computer shows a smooth picture (Smooth mode, Automatic) instead of a few pictures a second. What the app picks for your computer by its speed (a second mask model, 256-pixel drawing in live video) is picked once and kept, where it used to be measured again at every start and could come out differently. For a new install the picture size starts at 1280 x 720. New and off unless you choose it: a **Cloud model** card under **More options**. **Fix Blueish Cam** is gone (it did nothing in live video); **Destroy** is gone (close the window). Some names are plainer: **Live** is **Start webcam**, **Virtual camera** is **Show it in Zoom, Meet, Teams**, **Occlusion Mask** is **Keep hands and objects in front of the face**, **Async swap** is **Smooth mode**, **Swap model** is **Face model**, **Face Enhancer** is **Extra face detail**, **Resolution** is **Picture size**, **Det size** is **Face search size**, **Transparency** is **Swap strength**. The mouse wheel no longer changes a menu or slider it happens to pass over.

## Desktop app (new, not released yet)

The folder `app/` holds a desktop app for faceswapper: the three steps on the left, your picture in the middle, **More options** on the right, and a **Stop** button where the preview window used to be closed. It is the same program underneath, with the same options; it keeps its own copy of the settings, in the app's folder (Setup shows where). There is no download yet; until there is one, it runs from this folder. `python run.py` works as before.

```bash
cd faceswapper/app
npm install
npm start
```

That needs [Node.js](https://nodejs.org) 22 or newer. If you installed faceswapper as in step 1, the app uses that installation. If not, it installs what it needs by itself, after one more line, which needs [uv](https://docs.astral.sh/uv/) and is only needed when running from this folder (a built app carries the result):

```bash
npm run wheel
```

- **Setup, Install** downloads [uv](https://docs.astral.sh/uv/) (one fixed version, checked against its published checksum), Python 3.12 and the packages into the app's own folder: about 700 MB to download and 2 GB on disk on a Mac (measured). On Windows it has not been run yet; the files it lists come to about 700 MB, or about 2.4 GB on a PC with an NVIDIA card. Every step is shown before anything runs, and nothing else on the computer is changed.
- You do not need Homebrew, Python, or (on Windows) the C++ Build Tools for this. The one package that needed a compiler, insightface, is installed without the single compiled file it has, which faceswapper does not use.
- ffmpeg (only for video files) and OBS (for the virtual camera) are still separate programs. Setup shows whether they are there and can install them with Homebrew or winget, again showing the command first.

What else is different from the window `python run.py` opens:

- A start with a **cloud model** asks first, with the price a minute and the most that start can cost.
- When the app quits, or dies, the program behind it stops by itself: the camera is let go and a paid cloud session is ended.
- **A different face for each person** is not offered (it needs a window of its own).

**What has been tested:** on a Mac (M2 Max), the whole of it with a video clip standing in for the camera: the three steps, the live picture, options changed while it runs, Stop, a paid start refused, quitting, the app killed with the webcam on, and a real install into an empty folder followed by a face swap on what it installed. The test is `npm test -- <a clip of one person facing the camera> <a face photo>` in `app/`, with `FACESWAPPER_APP_E2E_INSTALL=1` in front for the install part (see `app/test/e2e.mjs`). **Not tested yet:** anything on Windows (only the Python side's tests run there); a real camera through the app, and so the question macOS asks about the camera; a cloud model with a real Reactor account; a signed, installable build (`npm run dist` has not been run); updating itself.

How it works, for the curious: `app/main.js` starts `python run.py --engine`. `modules/engine.py` then runs the usual window without a screen and answers the app on this computer only (127.0.0.1, behind a random word made at each start). Every click in the app is a click on that hidden window, so the labels, the checks, the costs and the settings file are the window's own. `npm run dist` builds the installers into `app/dist`; a Mac build has to be signed and notarized before anyone else can open it.

## How fast is it?

| Computer | Speed with the occlusion mask on |
| --- | --- |
| MacBook Pro, M2 Max (measured) | about 20 frames per second at 1280 x 720 |
| Windows or Linux PC, NVIDIA card | not measured yet, see below |
| PC without a graphics card (cloud test machines, measured before Smooth mode) | about 1 frame per second: fine for photos and video files. Live now uses Smooth mode there by itself, which has not been measured on such a machine yet |

Under the three steps the window shows which swap model runs on which hardware and how the mask does, for example `This computer: Face swap model: inswapper_128 on CoreMLExecutionProvider (31 ms per pass). | Occlusion mask: xseg_2 (6.2 ms per pass)`. Please include that line and the window's title when you report a problem. If one mask pass takes under 4 ms the first time, the app adds a second model (`xseg_2 + xseg_3`) for cleaner edges, and keeps to that choice.

**What has been tested:** everything above on a Mac (M2 Max) with a real camera. How closely the swap follows a moving face is measured with `tests/live_replay.py`, which plays a video through the live loop at camera pace (`--slow-ms` and `--slow-look-ms` slow the swap model and the face search down to stand in for a slower computer). On every change, automated tests and a real face swap also run on Windows, Linux and macOS machines without a graphics card. **It has not been run on a real NVIDIA card yet**, so if something is off there, please open an issue.

## If something goes wrong

- **Windows: `pip install` stops at insightface with "Microsoft Visual C++ 14.0 or greater is required"**: the Build Tools did not finish installing. Run the last `winget` line again, open a new PowerShell window, and repeat the `pip install` line. If it still stops there: open **Visual Studio Installer** from the Start menu, click **Modify** next to Build Tools 2022, tick **Desktop development with C++**, click **Modify**, wait for it to finish, then repeat the `pip install` line in a new PowerShell window.
- **Windows: "ffmpeg is not installed" or "git is not recognized"**: open a new PowerShell window; the one used for `winget` does not see the new programs.
- **"'Show it in Zoom, Meet, Teams' is not working (no virtual camera)"**: OBS is not installed, the one-time step above was skipped, or OBS is running its own virtual camera. Fix that, then switch **Show it in Zoom, Meet, Teams** off and on.
- **The face is not swapped while my hand covers it completely**: expected. Whatever part of the face is visible stays swapped, and the rest comes back as soon as it is visible.
- **Hair hanging over my face gets a face painted on it**: start with a different mask model. Mac: `DLC_OCCLUDER=xseg_1,xseg_2 python run.py --execution-provider coreml`. Windows: run `$env:DLC_OCCLUDER="xseg_1,xseg_2"` first.
- **Too slow**: first check which hardware is in use. The first line in the terminal window names it after `accelerator:`; `CPU (no NVIDIA driver found ...)` means the NVIDIA driver is missing, so install it (step 3 under Install). The `This computer:` line in the window names it too (`on CUDAExecutionProvider` on an NVIDIA card, `on CoreMLExecutionProvider` on a Mac; it says so when no graphics card is in use), and before the window opens the terminal prints `Face swapper model loaded successfully (CoreMLExecutionProvider)` on a Mac or `(CUDAExecutionProvider)` on an NVIDIA card when the graphics hardware runs the swap. If it prints `... did not start, so the face swap runs on the CPU`, the graphics hardware is not being used: on a PC with an NVIDIA card, redo the NVIDIA step under Install. If the hardware is right and it is still slow, open **More options**: set **Picture size** to 640 x 480, set **Extra face detail** to None, or switch off **Keep hands and objects in front of the face**. **Smooth mode** is on by itself where the swap model is that slow (one pass over 45 ms), and the `This computer:` line says so.
- **The face looks soft or grainy close to the camera**: `inswapper_128` (the default, the model the original app used) draws the face at 128 pixels. For photos and videos the app draws a face at 256 pixels instead once its square (the face plus a margin) spans more than about 150 pixels of the picture, where one pass of the model takes under 100 ms (the `This computer:` line shows the time). It runs the model 4 times on interleaved pixels: each close face takes about 3.5 times as long to swap, and our test video took about twice as long on an M2 Max. In live video it does that only where one pass takes under 4 ms (a fast graphics card; on an M2 Max it takes about 30 ms), decided the first time and then kept, so the picture does not change from one start to the next (**Back to recommended settings** measures again). It is not done for a single face with **Smooth mode** on; elsewhere the 128-pixel face is stretched and sharpened a little (`DLC_SWAP_SHARPEN=1` for more, `0` for none). `DLC_SWAP_BOOST=0` turns the 256-pixel drawing off; `DLC_SWAP_BOOST=1` uses it however slow the hardware is, live video included (except a single face with Smooth mode on). For sharper eyes in live video, pick **GPEN-256** under **Extra face detail** (about 80 ms more per frame on the M2 Max).
- **The swapped face has a different colour from the rest of the picture, or I want the source person's skin tone**: the app shifts the swapped face to the colour of the face it covers, because the model tints it with the light of the source photo. `DLC_COLOR_MATCH=0` turns that off.
- **I want to try the newer swap models**: pick one under **Face model** (in **More options**). It switches while the webcam runs (the preview pauses a few seconds while the model loads) and is remembered; a model you have not used before is downloaded first (400 to 560 MB). `hyperswap_1a_256` and `hyperswap_1b_256` draw the face at 256 pixels and look different from the original. AlphaFace gave the most natural close-ups in our tests but is about 6 times slower (197 ms per face on the M2 Max), so it suits fast graphics cards. **Auto** is `inswapper_128`.

## What is different from the original

- `modules/processors/frame/face_swapper.py`: the occlusion mask (XSeg models; the downloaded files are checked against known fingerprints before use) and the choice of models by measured speed; on a Mac and on a plain processor the mask is computed while the swap model runs; inswapper_128 drawn at 256 pixels where the hardware is fast enough, pasted up to the face's edge and colour-matched; the 256-pixel swap models (HyperSwap, AlphaFace) under **Face model**; when the swap model loads, the app says which hardware really runs it.
- `modules/face_analyser.py`: several source photos of one person averaged into one face.
- `modules/processors/frame/face_enhancer.py` and `_onnx_enhancer.py`: the face enhancers respect the mask too.
- `modules/ui.py`: the three-step window with **More options** and **Back to recommended settings**; the occlusion mask and virtual camera switches; several source photos; settings, photo and camera remembered; in live video the face is looked for by the camera's clock and carried forward in between, Smooth mode comes on by itself on a slow computer, and the swap is held for up to 2 seconds while a hand hides the face from the detector.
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
- Swap models HyperSwap (FaceFusion Labs, ResearchRAIL licence: research use) and AlphaFace ([paper](https://arxiv.org/abs/2601.16429), marked non-commercial), in the ONNX versions published by [FaceFusion](https://github.com/facefusion/facefusion-assets). They are downloaded only when you pick them under **Face model**; none is stored in this repository.
