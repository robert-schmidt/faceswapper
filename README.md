# faceswapper

[![tests](https://github.com/robert-schmidt/faceswapper/actions/workflows/tests.yml/badge.svg)](https://github.com/robert-schmidt/faceswapper/actions/workflows/tests.yml)
[![app](https://github.com/robert-schmidt/faceswapper/actions/workflows/app.yml/badge.svg)](https://github.com/robert-schmidt/faceswapper/actions/workflows/app.yml)

Real-time face swap for your webcam.

Every feature can be tried for 5 minutes of swapping; after that faceswapper asks for a code. See [Trial and licence](#trial-and-licence).

<p align="center"><img src="docs/app-live.jpg" width="100%" alt="The faceswapper app: the three steps on the left (face photo, camera, Stop), under them the model in use with a Change button, and the live picture with the swapped face in the middle"></p>

What it does:

- **Three steps, nothing to choose.** Choose a face photo, pick your camera, click **Start webcam**. Every other option is behind **More options**, already on its recommended setting, with a line under it saying what it does.
- **The swap stays on the face.** [The original app](#credits-and-license) looks for the face every few frames and paints the swap where the face was in between, so on a moving head it trailed behind (on a slow computer by up to a second). Here the face is looked for by the camera's clock, and carried forward along its movement in between. Where the swap model is slow, the picture no longer waits for it (**Smooth mode**, automatic). Measured on an M2 Max with a head moving across the picture (eyes 140 pixels apart): the swap was off by 9 pixels on average and 36 at worst before, 3 and 7 now. With the swap model made six times slower to stand in for a slow graphics card: 36 and 122 before, 2 and 8 now, at 30 pictures a second instead of 5. With the face search slowed as well, as on a computer without a graphics card: 50 and 167 before, 2 and 4 now, at 7 pictures a second instead of 4. These slow cases are a fast computer slowed down; a real slow computer has not been measured yet.
- **Occlusion mask.** When a hand, cup, phone or microphone passes in front of your face, it stays in front. In the original, the swapped face gets painted over it. In video and live, the part of the face still visible stays the swapped face: once the app has seen the face uncovered, it remembers how it looked and gives the swap model a whole face to work from.
- **Virtual camera.** One switch makes the swapped video show up as a webcam called "OBS Virtual Camera" in Zoom, Meet, Teams, Discord and so on.
- **Adapts to your computer.** The first time, it times the mask model on your hardware and adds a second model only if your graphics card is fast enough; it keeps to that choice afterwards. It also prints which hardware really runs the swap, so a graphics card that silently is not being used gets noticed.
- **More from the original model.** It keeps the original swap model, inswapper_128, which testers preferred to newer ones, and gets more out of it. Where the hardware is fast enough (a graphics card or Apple Silicon, not a plain processor), close faces in photos and videos are drawn at 256 pixels instead of 128; live video does that too where one model pass takes under 4 ms, which needs a fast graphics card. With the occlusion mask on, the whole face is swapped up to its edge, including jaw and cheeks. The swapped face takes the colour of the light in your video. In local tests the swapped face looked more like the source person on every head angle (ArcFace similarity 0.67 to 0.74 on faces turned 25 degrees or more).
- **A cloud model, if you want one (optional, paid, off by default).** The swap on your computer changes the face. Under **More options**, **Model**, you can pick a cloud model that replaces the whole person instead, the way Decart's Lucy does, paid by the minute from your own account at [Reactor](https://reactor.inc). See [Cloud model](#cloud-model-the-whole-person-optional-paid). It is built and tested against Reactor's client, but we have not yet run it with a real account.
- **Several photos of the person.** Pick a front photo and one or two turned to the side: the app averages them into one face, which looked more like the person than any single photo (0.60 to 0.74 against other pictures of them).
- **A desktop app (new).** One window for Mac and Windows with the three steps, your picture and the options. It installs Python and its packages by itself, into its own folder: no Terminal, no Homebrew, no compiler. See [The desktop app](#the-desktop-app). The Python window works as before.

> **Use it responsibly.** Only use a face you have permission to use, say clearly that the video is a face swap, and never use it to deceive or impersonate anyone. You are responsible for what you do with it.

The faces in the pictures on this page are fictional and AI-generated, and a video clip stands in for the camera.

## Contents

- [Two ways to run it](#two-ways-to-run-it)
- [Trial and licence](#trial-and-licence)
- [The desktop app](#the-desktop-app)
- [The Python window](#the-python-window)
- [What should I select under More options?](#what-should-i-select-under-more-options)
- [Cloud model: the whole person (optional, paid)](#cloud-model-the-whole-person-optional-paid)
- [How fast is it?](#how-fast-is-it) · [If something goes wrong](#if-something-goes-wrong) · [Development](#development)

## Two ways to run it

Both run the same program, the same models and the same options. Pick one; they do not get in each other's way.

| | The desktop app (new) | The Python window |
| --- | --- | --- |
| What you see | One window: the three steps, your picture, the options | A small window with the three steps, and a second one with the picture |
| Installing | The app does it, from its Setup page | You type the commands below into a terminal |
| Runs on | Mac with Apple silicon and macOS 14 or later; Windows 10 or 11, 64-bit | Mac with Apple silicon; Windows 10 or 11 |
| Get it | Download it from the [latest release](https://github.com/robert-schmidt/faceswapper/releases/latest) | `git clone`, see [The Python window](#the-python-window) |
| Settings | In the app's own folder | `switch_states.json` in the `faceswapper` folder |

## Trial and licence

faceswapper runs as a trial until you enter a code. Both ways of running it share the same trial and the same licence.

- **The trial is 5 minutes of swapping in all, with every feature**: the live webcam, the preview, saving a photo or a video, the enhancers, and a cloud model if you use one. Only time while the webcam or the preview is running, or a photo or video is being swapped, counts, also when no face is in the picture; an open window with the webcam off costs nothing. The time is counted in steps of 10 seconds, and each start of the program that swaps anything uses at least one step: a single photo from the command line costs 10 seconds. The first swap after each start waits for the server's answer, usually a fraction of a second; on a slow connection the webcam picture can take a few seconds to appear.
- **The trial needs the internet.** The time is counted by our licence server (`chronic.ro`) for this computer, so installing again, deleting the app's folder or switching between the desktop app and the Python window does not start a new trial. Without a connection the trial waits and says so; no time is lost.
- **When the time is used up**, a window asks for a code and nothing is swapped until one is entered. A video that was being saved at that moment is not saved. **Get a code** opens [the request page](https://chronic.ro/apps?app=faceswapper): say what you need the app for and we answer by email.
- **With a code**, the app asks the server once. The signed answer is kept on your computer and checked there from then on, so an unlocked copy works without the internet. The one exception is a code with an end date: its end is checked with the server at every start, so it needs a connection then. A code is good for the number of computers it was made for; entering it again on a computer that already has it takes no further place. To move it to another computer, write to us and we free the old one's place.
- **You can enter a code at any time**: in the desktop app under **About**, **Licence**, or with **Enter a code** above **More options**; in the Python window with **Enter a code**; or on the command line with `python run.py --code XXXXX-XXXXX-XXXXX-XXXXX`.

**What the check sends.** An identifier of this computer (a SHA-256 hash of the system's hardware identifier, from which the identifier itself cannot be read back), the name `faceswapper`, its version, the system (`mac`, `win` or `linux`), a random number, and either how many seconds are asked for or the code. No picture, no file name, no account. Like every web server, ours sees the internet address a request comes from, and its access log records it, as on any website. The licence records keep only a salted hash of it, to limit abuse.

**Where the licence is kept.** In `licence.json`, in `~/Library/Application Support/faceswapper` on a Mac, `%APPDATA%\faceswapper` on Windows and `~/.config/faceswapper` on Linux. If the file is deleted, enter the code again: the computer keeps its place.

**Without a window** (`-s`, `-t`, `-o`): the run waits up to 8 seconds for the server's answer, and ends with exit status 3 and a sentence saying why if the trial is used up or the server cannot be reached. A photo or video that the trial's time did not cover in full is not saved. With `--code`, a code that is refused is reported; the run carries on if this computer is unlocked already or still has trial time.

## The desktop app

For people who would rather not type commands. The three steps are on the left, your picture with the new face is in the middle, **More options** opens on the right, and **Stop** is where **Start webcam** was. Underneath it is the same program as the Python window: every click in the app is a click on that window, kept out of sight.

<table>
<tr>
<td width="33%"><img src="docs/app-setup.jpg" alt="The Setup page before the first install: Python and packages, not installed yet, about 700 MB to download, with an Install button; the models; the engine; ffmpeg and OBS already installed"></td>
<td width="33%"><img src="docs/app-more-options.jpg" alt="More options open on the right while the webcam is on: Back to recommended settings on top, then the card Model with Where the swap is made and Face model, each with a line saying what it does, and the other cards closed below"></td>
<td width="33%"><img src="docs/app-cloud-model.jpg" alt="A cloud model chosen on the card Model: what it does, what it costs and its limits, the box for the key; the Start webcam button and the model line on the left show the price, about $0.10 a minute"></td>
</tr>
<tr>
<td valign="top"><b>Setup</b><br>What is missing, what installing it downloads, and one button.</td>
<td valign="top"><b>More options</b><br>Already on the recommended settings; each has a line saying what it does.</td>
<td valign="top"><b>Cloud model</b><br>Optional and paid: the price is on the button before you click.</td>
</tr>
</table>

**Download:** the [latest release](https://github.com/robert-schmidt/faceswapper/releases/latest) has a `.dmg` for Macs with Apple silicon (macOS 14 or later; Intel Macs are not supported), signed and notarized, and a setup `.exe` for 64-bit Windows 10 or 11. The Windows installer is not code-signed, so your browser and then Windows (SmartScreen) may warn: keep the file, then click **More info** and **Run anyway**. On a Mac, open the `.dmg`, drag faceswapper into Applications and open it from there. The other files of a release are for the app's own updates.

### First start

1. Open faceswapper. The first time it opens on **Setup**, which lists what it needs.
2. Click **Install**. It shows every step before anything runs, then downloads [uv](https://docs.astral.sh/uv/) (one fixed version, checked against its published checksum), Python 3.12 and the packages into the app's own folder: about 700 MB to download and 2 GB on disk on a Mac (measured). On a PC with an NVIDIA card it adds the files for the card, about 2.4 GB to download in all.
3. The program behind the app then starts by itself and downloads the models, about 1 GB, the first time. The window says **Getting ready** meanwhile, and whether it is downloading or only loading. Later starts only load the models, which takes 10 to 20 seconds on a recent Mac and up to a minute on a slow computer; they download something only if a model is missing (a first start that was cut short, a face model you chose and did not let finish).

You do not need Homebrew, Python or, on Windows, the C++ Build Tools. Two other programs are separate. Setup shows whether they are there and, if Homebrew (Mac) or winget (Windows) is on the computer, can install them, showing the command first; otherwise it links to how to install them:

- **OBS**, for **Show it in Zoom, Meet, Teams**: it provides the camera called "OBS Virtual Camera". On a Mac, one time only: open OBS, click **Start Virtual Camera**, allow it if macOS asks, click **Stop Virtual Camera**, quit OBS.
- **ffmpeg**, only for swapping a face in a video file.

### Use it

1. **Face photo**: click the box, or drop a photo on it. A clear, front-facing photo; two or three photos of the same person at once (front, turned left, turned right) look more like them.
2. **Camera**: pick yours.
3. Click **Start webcam**. If macOS asks whether faceswapper may use the camera, allow it. Your picture with the new face appears in the window. Click **Stop** to end it.

Switch on **Show it in Zoom, Meet, Teams** and pick the camera named **OBS Virtual Camera** in the other app. The photo, the camera and the switch are remembered.

Under the steps, **Model** shows the model in use, for example **Automatic (inswapper_128), on this computer**; **Change** opens **More options** on that card. **Model** is the first card there: **Where the swap is made** (on this computer, or a [cloud model](#cloud-model-the-whole-person-optional-paid)), then the settings of the one chosen: the **Face model** on this computer, or the key and **Stop by itself after** for a cloud model. The other cards have the same options as the Python window, described [below](#what-should-i-select-under-more-options), and **Swap a face in a photo or video file**, which makes a new file instead of using the webcam. While a cloud model is chosen, **Smooth mode** and **Show speed** are greyed out (if the webcam on this computer is on, once you stop it), and a line on top of a card says what of it the cloud model does not use.

**Setup** (what the app needs on this computer) and **About** are next to **More options** at the bottom left. Each of the three closes with the **X** at its top right, or with Esc.

### What it puts on your computer

An installed app keeps its Python and packages, the models and your settings in one folder, which **Setup** shows under **Where faceswapper keeps its things** (with a button that opens it). Updates are downloaded into the system's cache folder, and ffmpeg and OBS, if Setup installs them, go where Homebrew or winget puts them.

- Mac: `~/Library/Application Support/faceswapper`
- Windows: `%APPDATA%\faceswapper`

A Reactor key, if you use a cloud model, is in the system keychain and not in that folder. To remove faceswapper completely, first click **Forget the saved key** if you saved a Reactor key. Then remove the app (on Windows under **Installed apps**, or **Apps & features** on Windows 10; on a Mac from the Applications folder) and delete that folder, and the folder `faceswapper-app-updater` in `~/Library/Caches` (Mac) or `%LOCALAPPDATA%` (Windows) if it is there.

### Updates

An app installed from a release looks for a newer release of this repository when it starts, downloads it in the background, and **About** then offers **Restart to update**. On a Mac the app has to be in the Applications folder for that; About says so when it is not. Updating from 0.1.0 to 0.1.1 is the first update there has been; it had not been tried when 0.1.1 was released.

### What is different from the Python window

- A start with a **cloud model** asks first, with the price a minute and the most that start can cost.
- When the app quits, or dies, the program behind it stops by itself: the camera is let go and a paid cloud session is ended.
- **A different face for each person** is not offered (it needs a window of its own).
- It keeps its own settings, so what you set in the Python window is not changed by it.

### What has been tested

- **On a Mac (M2 Max)**, with a video clip standing in for the camera: the three steps, the live picture and that a face in it really is swapped, options changed while it runs, Stop, a paid start refused, quitting, the app killed with the webcam on, and a real install into an empty folder followed by a face swap on what it installed.
- **The released Mac build**, signed and notarized, with macOS's hardened runtime: it starts, its engine downloads and loads the models into the app's own folder, and it quits cleanly. Its install steps were run by hand for this, and no camera was used.
- **On GitHub's clean Mac and Windows machines**, on every change to the app: Setup installs Python and the packages, the engine starts on them and loads the models, the app quits and the engine with it (`.github/workflows/app.yml`).
- **Not tested yet:** a real camera through the app, and so the question macOS asks about the camera; a person using it on a real Windows PC; an NVIDIA card; a cloud model with a real Reactor account; the downloaded app on another Mac; the Windows installer itself (it is built on a Mac, and what GitHub's Windows machine runs is the app from this folder, not the installer); updating itself.

## The Python window

The way faceswapper has always been run: installed by hand, started from a terminal.

<p align="center"><img src="docs/window.jpg" width="640" alt="The Python window: 1. Choose face photo, 2. Camera, 3. Start webcam, a switch to show it in Zoom, Meet, Teams, and More options underneath"></p>

### 1. Install

#### Mac (Apple Silicon: M1 or newer)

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

#### Windows (10 or 11)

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

### 2. Start it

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

### 3. Use it as your webcam

1. Click **1. Choose face photo** and pick a clear, front-facing photo. For a closer likeness, select two or three photos of the same person at once (front, turned left, turned right; hold Cmd or Ctrl to pick several): their faces are averaged.
2. Pick your camera under **2. Camera**, and switch on **Show it in Zoom, Meet, Teams**.
3. Click **3. Start webcam**. If macOS asks for camera access, allow it and click again.
4. In Zoom, Meet, Teams or Discord, pick the camera named **OBS Virtual Camera**.

Keep the "Live Preview" window open while you use it (minimised is fine). The photo, the camera and the switch are remembered, so next time it is one click on **3. Start webcam**.

### 4. Update it

In the `faceswapper` folder:

```
git pull
```

then start it as usual. Your settings, face photo and camera are kept (they are in `switch_states.json` in that folder). Only if it then stops with `No module named ...`, repeat the `pip install -r requirements.txt` line from Install. The window's title shows the version you are running, for example `faceswapper 2026.12 (2026-12-12 1a2b3c4)`.

An update does not change how the swapped face is drawn (the model, the mask, the colour) unless **What changed** below says so.

## What should I select under More options?

Nothing. Every option there is already on the setting that works best for most people, and the app picks the rest for your computer the first time the webcam starts and keeps to it, so the picture does not change from one start to the next. If you changed something and want it back, click **Back to recommended settings**. Options you set in an older version are kept; in the Python window the button then reads **More options (some are changed from the recommended settings)**, and the same click puts them back.

| Option | Leave it on | What it does |
| --- | --- | --- |
| Keep hands and objects in front of the face | on | A hand, cup or microphone in front of your face stays visible. |
| Swap everyone in the picture | off | On: every face the camera sees gets the new face. |
| A different face for each person | off | You choose a face photo for each person. Slower. Not in the desktop app. |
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

## Cloud model: the whole person (optional, paid)

A tester asked why this app cannot work like Lucy 2.6. Lucy does not swap a face: a large model in a data centre redraws the whole person (face, hair, body, usually the clothes) from one photo. No home computer runs such a model at live speed, so it can only be rented by the minute. That is what this option does, and why it is off unless you choose it.

**What we use and why.** Lucy itself was not open to us: signing up at Decart did not work in December 2026, fal.ai stops hosting it on 27 December 2026, and the model fal names as its replacement (Eden Live) restyles the whole picture and takes no photo of a person. [Reactor](https://reactor.inc) rents two models that do Lucy's job and has a client this app can use directly:

| Model | What it does | Price | Notes |
| --- | --- | --- | --- |
| XMAX X2.1 | Replaces the person with the one in your photo, following a written instruction the app sends | about $0.10 a minute ($6.12 an hour) | Delay and picture size are not published for this version |
| Vidu S2-Editing | Replaces the person with the one in your photo | about $0.42 a minute ($25.20 an hour) | 952 x 544 picture; no delay is published for this version (its maker gives about 2.3 seconds for its newer one) |

Prices are Reactor's on 13 December 2026 and are fixed in the app (`modules/cloud.py`); check [Reactor's price list](https://api.reactor.inc/pricing) if in doubt.

**To use it:**

1. In the desktop app, skip this step: Setup has already installed it (unless the app runs on the Python window's `venv`, see [Development](#development)). For the Python window: in the `faceswapper` folder, install Reactor's client and a library for your computer's keychain, then start it again. On a Mac: `venv/bin/python -m pip install -r requirements-cloud.txt`. On Windows: `venv\Scripts\python -m pip install -r requirements-cloud.txt`.
2. **More options**, **Model** (in the desktop app also **Change** under the three steps): pick a model under **Where the swap is made**.
3. Click **Get a key**. It opens Reactor in your browser: create an account or sign in, click your user icon, open **API Keys**, create a key, paste it into the box and click **Check and save**. The check is free. The key is kept in your computer's keychain (Keychain on a Mac, Credential Manager on Windows), never in the app's folder. You can also set it as `REACTOR_API_KEY` before starting the Python window (or the desktop app from that terminal); it then uses that one and takes none in the window.
4. Choose a face photo and click **Start webcam** (**3. Start webcam** in the Python window). The button shows the price while a cloud model is chosen; the desktop app also asks before it starts.

**What it costs and how it is kept in check.** You pay Reactor from your own account for every second from the moment it has a machine ready for you, a few seconds before the first picture, until you close the preview window (in the desktop app: until you click **Stop**), also while nothing moves. Waiting for a machine is free. The window says when the paying starts, shows the running cost every 15 seconds and the total at the end. **Stop by itself after** (10 minutes unless you change it) ends the session for you, Reactor is told the same limit and ends it on its side too, and if the app crashes Reactor ends the session after 30 seconds (those are paid). To go back, pick **On this computer** or click **Back to recommended settings**: either one also ends a cloud session that is running.

**Limits, plainly:**

- Your camera video and your first face photo are sent to Reactor while it is on. The photo goes as a fresh copy: turned upright, without its file name or what the camera wrote into the file. Nothing is sent when the swap is made on this computer.
- The picture in a video call keeps the model's own shape: fitted into the size you chose, with dark edges where it does not fill it.
- It replaces the whole person, not just the face, so it will not look like the local swap, and there is a delay.
- Reactor checks photos and instructions and ends a session that breaks [its rules](https://www.reactor.inc/legal/acceptable-use), which forbid impersonating a person without their consent. The same goes here as for the rest of this app: only a face you have permission to use.
- The mask, the sliders, Smooth mode, **Show speed** and the switches for several people do not apply to it. **Smooth mode** and **Show speed** are greyed out while it is chosen (if the webcam on this computer is on, once you stop it); the others can still be changed, because a photo or video file is still swapped on this computer with them, and with the **Face model** chosen under **On this computer**.
- No sound is sent or changed.
- **Not yet run with a real account.** It is written against Reactor's published client and documentation and tested with a stand-in for their service (what is sent, that a session is always ended, where the key is kept). How good the likeness is, and the real delay, we do not know yet. If you try it, please tell us what you see.

## What changed

- **Desktop app 0.2.0** (14 December 2026, the Python window and the command line too): faceswapper is now a trial until a code is entered: 5 minutes of swapping with every feature, then a window asks for a code. See [Trial and licence](#trial-and-licence) for what counts, what the check sends and where a code comes from. The trial needs the internet; an unlocked copy does not, unless its code has an end date. An installed 0.1.0 or 0.1.1 updates itself to this version, and those two releases are no longer offered for download. It changes how the face is drawn in one place, **a hand in front of the face** (new in 0.1.2, which was not released on its own; its entry below is part of this version). A head that turned quickly and was then held aside could be completed from the earlier, front view for as long as it stayed turned; a turn is now recognised a little earlier when the far eye or the nose is hidden and the near corner of the mouth is not. And something resting over a corner of the mouth, a microphone for example, no longer makes the face switch between completed and not several times a second. Both were measured on a model of a head with noisy key points, not on a camera, and each has a price in a narrow case: a hand over the nose alone on a face already turned 20 to 35 degrees is more often drawn as before instead of completed, and with very noisy key points a microphone at a corner of the mouth on a head turned about 20 degrees can be completed from the front view for up to half a second. Two fixes for saving a video, both found on GitHub's test machines: with ffmpeg 9 no frame was extracted when a video is processed through files on disk (always with **A different face for each person**, otherwise only when the faster way fails), because ffmpeg dropped an option that was passed to it; and where ffmpeg is a launcher on the PATH, as Chocolatey and Scoop install it on Windows, a job that was stopped left the real ffmpeg running with the video held open.
- **Desktop app 0.1.2** (13 December 2026, the Python window too): it changes how the face is drawn. The swap models copied the hairline of the face photo onto the face in the camera: with a fringe in the photo, a high forehead got a brown smear and patches (a tester's webcam), and a bald head got hair painted on (our own tests, with all three face models). The person in the photo is now read with the forehead made one skin colour, fading out just above the eyebrows (so hair that hangs right down to the eyebrows still counts in part); the hair in a swap is the camera person's own anyway. This also holds for the photos picked under **A different face for each person**. On two test faces the forehead pixels a swap darkened fell from 334 to 3 and from 398 to 0, and the rest of the face stayed as much like the photo or slightly more (11 pairs of faces, compared with both foreheads made flat). The likeness numbers elsewhere in this file were measured before this change and with the plain measure, which also rewards a copied hairline; by that measure 0.1.2 scores 0.00 to 0.09 lower on the same pairs. Checked on the tester's screenshots and on stock photos, not measured on a camera. **A hand in front of the face** no longer washes out the rest of it. With a hand over the mouth or nose the swap model drew the visible part weakly, close to the camera person's own face, and the face finder guessed the points under the hand, so the face was also drawn out of place. Each face is now remembered as it last looked uncovered: while something covers it, the hidden key points are put where that face had them, and the hidden part of the swap model's input is filled from the remembered picture (only the model's input; the hand stays the camera's own picture). A face counts as covered only when one of its five key points (eyes, nose, corners of the mouth) is covered, clearly less of it shows and it is not turned far aside, so a turned head or other light is not taken for a hand. When the head turns, the remembered view is taken again, so the hidden points are put where they are in a face turned the same way. The faces of the webcam are remembered apart from those of a file saved meanwhile. Measured with a real hand laid over 16 test pictures (8 moments of one stock clip, two source faces), against the swap of the uncovered face with the hand on top: the error on the visible face fell from 5.5 to 3.6 grey levels with the hand over the mouth, 7.5 to 3.0 over nose and mouth and 8.0 to 3.6 up to the eyes (better in all 16 each time); in live replay the swap was drawn 4.3 to 4.6 px from where the face really was instead of 6.1, at the same frame rate, with a little more jitter (the largest 5% of jumps from frame to frame: 3.8 to 4.7 px against 3.6). It needs one uncovered view of the face first and works from the frame after the hand arrives (in Smooth mode one model pass later). It does nothing for a single picture, for a hand that covers none of the key points (on the forehead, at the chin), for a face turned far aside or turned since it was last seen uncovered, or for a video whose frames are swapped several at a time, in no order (with **A different face for each person**, unless only one thread is used). A head turned with nothing in front of it was only checked on a model of a head, not on film. None of this was measured on a camera; before release a tester tried the build on a webcam and judged the picture by eye. On a Mac the app is ready sooner: the mask model, once prepared for the Mac's chip, is kept (about 180 MB for each mask model in use, in the models folder under `coreml-cache`; you can delete that folder at any time, it is made again) instead of prepared again at every start, about 11 seconds instead of about 20 on the one Mac it was measured on, an M2 Max. **Getting ready** now says whether a model is being downloaded or the models are only being loaded. Not tested: the download sentence on a real first start, and a damaged kept model on a real Mac (that case was tested with a stand-in for the program that loads it).
- **Desktop app 0.1.1** (13 December 2026, the Python window too): **Model** is now the first card under **More options**, with **Where the swap is made**, the **Face model** and a cloud model's key and limit in one place; the card **Webcam picture** is now **Face and picture**; with a cloud model chosen, **Smooth mode** and **Show speed** are greyed out (if the webcam on this computer is on, once you stop it) and a line on top of a card says what of it the cloud model does not use. In the app, the model in use is shown under the three steps, with **Change**; **Setup** and **About** are words instead of icons; **Setup**, **About** and **More options** close with an **X**, and the **Back to the picture** buttons are gone. It changes how the face is drawn in two places, both in the mask that keeps hands and objects in front of the face. A small spot inside the face that the mask took for something in front of it is now closed: it showed as a blotch of your own skin, on a tester's forehead for example. And in the middle of the face (eyes, nose, mouth) the new face is kept closer to the edge of something in front of it: the upper edge of a hand lying across the face, so less of the eyes just above it goes back to your own (17% of the visible eye area before, 12% now, on that tester's picture), the sides of a finger or a pen, the lower edge of a fringe. The edges of a hand coming in from the side keep the old, wider fade. Checked on two screenshots the tester sent and on a replayed stock clip, not yet on a camera.
- **Desktop app 0.1.0** (new): see [The desktop app](#the-desktop-app). It changes nothing in how the face is drawn.
- **2026.12**: the window is three steps, with everything else under **More options**. The face is drawn the same; it now stays on a moving head, and a slow computer shows a smooth picture (Smooth mode, Automatic) instead of a few pictures a second. What the app picks for your computer by its speed (a second mask model, 256-pixel drawing in live video) is picked once and kept, where it used to be measured again at every start and could come out differently. For a new install the picture size starts at 1280 x 720. New and off unless you choose it: a **Cloud model** card under **More options** (since 0.1.1 it is part of the card **Model**). **Fix Blueish Cam** is gone (it did nothing in live video); **Destroy** is gone (close the window). Some names are plainer: **Live** is **Start webcam**, **Virtual camera** is **Show it in Zoom, Meet, Teams**, **Occlusion Mask** is **Keep hands and objects in front of the face**, **Async swap** is **Smooth mode**, **Swap model** is **Face model**, **Face Enhancer** is **Extra face detail**, **Resolution** is **Picture size**, **Det size** is **Face search size**, **Transparency** is **Swap strength**. The mouse wheel no longer changes a menu or slider it happens to pass over.

## How fast is it?

| Computer | Speed with the occlusion mask on |
| --- | --- |
| MacBook Pro, M2 Max (measured) | about 20 frames per second at 1280 x 720 |
| Windows or Linux PC, NVIDIA card | not measured yet, see below |
| PC without a graphics card (cloud test machines, measured before Smooth mode) | about 1 frame per second: fine for photos and video files. Live now uses Smooth mode there by itself, which has not been measured on such a machine yet |

Under the three steps the window shows (the desktop app shows it under the picture) which swap model runs on which hardware and how the mask does, for example `This computer: Face swap model: inswapper_128 on CoreMLExecutionProvider (31 ms per pass). | Occlusion mask: xseg_2 (6.2 ms per pass)`. Please include that line and the version (the window's title; in the desktop app, the line under **About**) when you report a problem. If one mask pass takes under 4 ms the first time, the app adds a second model (`xseg_2 + xseg_3`) for cleaner edges, and keeps to that choice.

**What has been tested:** everything above in the Python window, on a Mac (M2 Max) with a real camera (for the desktop app see [What has been tested](#what-has-been-tested)). How closely the swap follows a moving face is measured with `tests/live_replay.py`, which plays a video through the live loop at camera pace (`--slow-ms` and `--slow-look-ms` slow the swap model and the face search down to stand in for a slower computer). On every change, automated tests and a real face swap also run on Windows, Linux and macOS machines without a graphics card. **It has not been run on a real NVIDIA card yet**, so if something is off there, please open an issue.

## If something goes wrong

The `DLC_...` settings named below are for the Python window (the desktop app sees them only when it is started from a terminal where they are set).

- **The desktop app says "The engine is not running"**: the page shows the last lines the program wrote, which usually name the reason. **Setup** has a button to start it again; include those lines when you report a problem.
- **The desktop app on Windows: the browser says the file "isn't commonly downloaded", or "Windows protected your PC"**: the installer is not code-signed. Keep the file, then click **More info** and **Run anyway**.
- **Windows: `pip install` stops at insightface with "Microsoft Visual C++ 14.0 or greater is required"**: the Build Tools did not finish installing. Run the last `winget` line again, open a new PowerShell window, and repeat the `pip install` line. If it still stops there: open **Visual Studio Installer** from the Start menu, click **Modify** next to Build Tools 2022, tick **Desktop development with C++**, click **Modify**, wait for it to finish, then repeat the `pip install` line in a new PowerShell window.
- **Windows: "ffmpeg is not installed" or "git is not recognized"**: open a new PowerShell window; the one used for `winget` does not see the new programs.
- **"'Show it in Zoom, Meet, Teams' is not working (no virtual camera)"**: OBS is not installed, the one-time step above was skipped, or OBS is running its own virtual camera. Fix that, then switch **Show it in Zoom, Meet, Teams** off and on.
- **The face is not swapped while my hand covers it completely**: expected. Whatever part of the face is visible stays swapped, and the rest comes back as soon as it is visible.
- **The face looks washed out behind my hand right after Live starts, or after my face was out of the picture for a few seconds**: the app has to see the face uncovered once (eyes, nose and mouth all showing) before it can keep it right behind a hand. Take the hand away for a moment.
- **Hair hanging over my face gets a face painted on it**: start with a different mask model. Mac: `DLC_OCCLUDER=xseg_1,xseg_2 python run.py --execution-provider coreml`. Windows: run `$env:DLC_OCCLUDER="xseg_1,xseg_2"` first.
- **Too slow**: first check which hardware is in use. In the desktop app, read the `This computer:` line under the picture; on a PC with an NVIDIA card, install the NVIDIA driver and open faceswapper again: **Setup** then offers to install the card's files. In the Python window: the first line in the terminal window names it after `accelerator:`; `CPU (no NVIDIA driver found ...)` means the NVIDIA driver is missing, so install it (step 3 under Install). The `This computer:` line in the window names it too (`on CUDAExecutionProvider` on an NVIDIA card, `on CoreMLExecutionProvider` on a Mac; it says so when no graphics card is in use), and before the window opens the terminal prints `Face swapper model loaded successfully (CoreMLExecutionProvider)` on a Mac or `(CUDAExecutionProvider)` on an NVIDIA card when the graphics hardware runs the swap. If it prints `... did not start, so the face swap runs on the CPU`, the graphics hardware is not being used: on a PC with an NVIDIA card, redo the NVIDIA step under Install. If the hardware is right and it is still slow, open **More options**: set **Picture size** to 640 x 480, set **Extra face detail** to None, or switch off **Keep hands and objects in front of the face**. **Smooth mode** is on by itself where the swap model is that slow (one pass over 45 ms), and the `This computer:` line says so.
- **The face looks soft or grainy close to the camera**: `inswapper_128` (the default, the model the original app used) draws the face at 128 pixels. For photos and videos the app draws a face at 256 pixels instead once its square (the face plus a margin) spans more than about 150 pixels of the picture, where one pass of the model takes under 100 ms (the `This computer:` line shows the time). It runs the model 4 times on interleaved pixels: each close face takes about 3.5 times as long to swap, and our test video took about twice as long on an M2 Max. In live video it does that only where one pass takes under 4 ms (a fast graphics card; on an M2 Max it takes about 30 ms), decided the first time and then kept, so the picture does not change from one start to the next (**Back to recommended settings** measures again). It is not done for a single face with **Smooth mode** on; elsewhere the 128-pixel face is stretched and sharpened a little (`DLC_SWAP_SHARPEN=1` for more, `0` for none). `DLC_SWAP_BOOST=0` turns the 256-pixel drawing off; `DLC_SWAP_BOOST=1` uses it however slow the hardware is, live video included (except a single face with Smooth mode on). For sharper eyes in live video, pick **GPEN-256** under **Extra face detail** (about 80 ms more per frame on the M2 Max).
- **The swapped face has a different colour from the rest of the picture, or I want the source person's skin tone**: the app shifts the swapped face to the colour of the face it covers, because the model tints it with the light of the source photo. `DLC_COLOR_MATCH=0` turns that off.
- **I want to try the newer swap models**: pick one under **Face model** (in **More options**, **Model**). It switches while the webcam runs (the preview pauses a few seconds while the model loads) and is remembered; a model you have not used before is downloaded first (400 to 560 MB). `hyperswap_1a_256` and `hyperswap_1b_256` draw the face at 256 pixels and look different from the original. AlphaFace gave the most natural close-ups in our tests but is about 6 times slower (197 ms per face on the M2 Max), so it suits fast graphics cards. **Auto** is `inswapper_128`.

## Development

The desktop app is in `app/`: [Electron](https://www.electronjs.org), plain JavaScript, no bundler. It needs [Node.js](https://nodejs.org) 22.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
cd app
npm install
npm run wheel      # once: builds the insightface package the app installs (see below)
npm start          # run it from this folder
npm test -- <a clip of one person facing the camera> <a face photo>   # needs the venv of The Python window; no camera, no keychain, nothing paid
npm run dist       # installers in app/dist: a dmg and a zip for Apple silicon; npm run dist -- --win for the Windows setup .exe
```

Run from this folder, the app uses the `venv` of [The Python window](#the-python-window) if you made one and Setup has not installed the app's own environment; otherwise Setup offers to install one. It keeps its things in the same folder as an installed app. `FACESWAPPER_APP_E2E_INSTALL=1` in front of `npm test` adds a real install into an empty folder (about 700 MB to download); `FACESWAPPER_APP_E2E_SMOKE=1 npm test` is the check GitHub runs on a clean machine: no clip needed, but it downloads about 1.7 GB (on Windows: `$env:FACESWAPPER_APP_E2E_SMOKE="1"; npm test`; see `app/test/e2e.mjs`). The Python side has its own tests: in the `faceswapper` folder, with the venv's Python, `python -m unittest discover -s tests`.

**How it works.** `app/main.js` starts `python run.py --engine`. `modules/engine.py` then runs the usual window without a screen and answers the app on this computer only (127.0.0.1, behind a random word made at each start). Every click in the app is a click on that hidden window, so the labels, the checks, the costs and the settings file are the window's own. insightface is the one package that needed a compiler; `npm run wheel` builds it without the single compiled file it has, which faceswapper does not use, and a built app carries the result.

**Signing.** On a Mac the build is signed with the Developer ID certificate in the keychain. With no certificate it fails; with only an Apple Development certificate it signs with that, which cannot be notarized (to try one out unsigned: `npx electron-builder --mac --dir -c.mac.identity=null -c.mac.forceCodeSigning=false`, then `codesign --force --deep --sign - dist/mac-arm64/faceswapper.app`). It is notarized when `APPLE_KEYCHAIN_PROFILE` names a `notarytool` profile: `APPLE_KEYCHAIN_PROFILE=<profile> npm run dist`. Without it the build is signed but not notarized: it opens on the Mac that built it, and macOS blocks it after a download on any other. To check a build:

```bash
codesign -dv --verbose=2 dist/mac-arm64/faceswapper.app   # flags=0x10000(runtime) and the Developer ID
xcrun stapler validate dist/mac-arm64/faceswapper.app      # the notarization ticket is attached
spctl -a -vv -t exec dist/mac-arm64/faceswapper.app        # source=Notarized Developer ID
```

The Windows installer is not code-signed. A release is these files from `app/dist`: the `.dmg`, the `.zip` and the `.exe`, their three `.blockmap` files, `latest-mac.yml` and `latest.yml` (not `builder-debug.yml` or the folders), on a GitHub release marked as the latest. Raise `version` in `app/package.json` before building: installed apps read the latest release and update only to a higher version.

## What is different from the original

- `modules/processors/frame/face_swapper.py`: the occlusion mask (XSeg models; the downloaded files are checked against known fingerprints before use) and the choice of models by measured speed; on a Mac and on a plain processor the mask is computed while the swap model runs; inswapper_128 drawn at 256 pixels where the hardware is fast enough, pasted up to the face's edge and colour-matched; the 256-pixel swap models (HyperSwap, AlphaFace) under **Face model**; when the swap model loads, the app says which hardware really runs it.
- `modules/face_analyser.py`: several source photos of one person averaged into one face.
- `modules/processors/frame/face_enhancer.py` and `_onnx_enhancer.py`: the face enhancers respect the mask too.
- `modules/ui.py`: the three-step window with **More options** and **Back to recommended settings**; the occlusion mask and virtual camera switches; several source photos; settings, photo and camera remembered; in live video the face is looked for by the camera's clock and carried forward in between, Smooth mode comes on by itself on a slow computer, and the swap is held for up to 2 seconds while a hand hides the face from the detector.
- `modules/onnx_optimize.py`: a model rewrite that makes the mask about four times faster on Apple Silicon.
- `modules/engine.py` and `app/`: the desktop app, see [The desktop app](#the-desktop-app) and [Development](#development).
- `tests/`: tests for all of the above.

Everything else, including image and video mode, works as in the [original README](https://github.com/hacksider/Deep-Live-Cam#readme).

## Donate

If you find any of my work useful, consider donating:

- SOL: `E8tLUC1RhBpRoF1we4onS5MkmpDQVVRvrqbE6Pyhufon`
- EVMs: `0x8F06CE722d269567EbaEe6eA4fECE247534587A7`
- BTC: `bc1q0jcp0e4muy53xlaxhz6pszgp8a9jpj6cmd95qh`
- XMR: `42dAQ4wvXHSJcT849sstmVMmp5vPWFbL7PdGvv1WGFiUfmnf78AXpVwbg3X4yZ2xc38QsxJrnniMSKMSJkd1STeLGrssaJs`

## Credits and license

- faceswapper started as a modified copy of [hacksider/Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) and is built on the work of its authors and contributors: please star and support the original. Same license here: AGPL-3.0, see `LICENSE`.
- Occlusion models: XSeg from [DeepFaceLab](https://github.com/iperov/DeepFaceLab), in the ONNX versions published by [FaceFusion](https://github.com/facefusion/facefusion-assets). They are downloaded on first start, not stored in this repository.
- Face models: [insightface](https://github.com/deepinsight/insightface), for non-commercial research use only.
- Swap models HyperSwap (FaceFusion Labs, ResearchRAIL licence: research use) and AlphaFace ([paper](https://arxiv.org/abs/2601.16429), marked non-commercial), in the ONNX versions published by [FaceFusion](https://github.com/facefusion/facefusion-assets). They are downloaded only when you pick them under **Face model**; none is stored in this repository.
