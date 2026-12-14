// faceswapper for the desktop. The window is a face for the Python program in this repository: main.js starts it as an
// "engine" (python run.py --engine, modules/engine.py), and every click in the window is a request to it. What the engine
// needs (uv, Python, the packages) is installed from here, each command shown before it runs. The app keeps nothing of its
// own: settings, models and the key are the Python program's, in this app's data folder.
const { app, BrowserWindow, ipcMain, protocol, shell, dialog, net, session, systemPreferences } = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const os = require('node:os');
const crypto = require('node:crypto');
const { spawn, execFile } = require('node:child_process');
const ABOUT = require('./about.json');

// FACESWAPPER_APP_DATA (another data folder) and FACESWAPPER_APP_HIDE (no window) also work in a built app: it is how a
// build is tried out without touching the person's own installation or screen. The other test switches are development only.
if (process.env.FACESWAPPER_APP_DATA) app.setPath('userData', process.env.FACESWAPPER_APP_DATA);
// One app for one data folder: a second one would start a second engine on the same camera, settings and installation.
if (!app.requestSingleInstanceLock()) { app.exit(0); return; }
app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });

const WIN = process.platform === 'win32', MAC = process.platform === 'darwin';
const DEV = !app.isPackaged;
const DRIVE = DEV && process.env.FACESWAPPER_APP_DRIVE;  // tests: a script that drives the real window
const PAGE = new Set(['index.html', 'app.css', 'app.js']);
const TYPES = { '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript' };
// modules/engine.py. Not 'save': where a file is written is only ever chosen in the save dialog (handlers.choose).
// 'code' and 'retry' are the licence dialog's: the engine checks the code with the licence server and decides.
const CLICKS = new Set(['set', 'photos', 'target', 'start', 'stop', 'key', 'forget', 'reset', 'random', 'swap', 'code', 'retry']);
const SEEN = { 'live/stream': 'live.mjpg', 'live/photo/source': 'photo/source', 'live/photo/target': 'photo/target' };  // what the page may look at
const PHOTOS = ['png', 'jpg', 'jpeg', 'webp', 'bmp'], VIDEOS = ['mp4', 'mov', 'mkv', 'avi', 'webm', 'm4v'];
const PYTHON = '3.12';  // the version the packages are tested with (.github/workflows/tests.yml)
const QUIT_WAIT_MS = 45000;  // the engine ends a paid cloud session before it stops: up to 10 s, and its own limit is 40

// The Python program: shipped inside the app, or in development the checkout this folder is part of.
const SHIPPED = DEV ? path.join(__dirname, '..') : path.join(process.resourcesPath, 'engine');
const data = (...p) => path.join(app.getPath('userData'), ...p);
// Where it runs from. Packaged: a copy beside the models it downloads, because an installed app must not change.
// Development: the checkout, whose models are already there.
const code = (...p) => (DEV ? path.join(SHIPPED, ...p) : data('engine', ...p));
const home = () => data('home');  // the engine's working folder: its settings file is written here, never into a checkout
const envDir = () => data('env');
const WHEELS = DEV ? path.join(__dirname, 'wheels') : path.join(SHIPPED, 'wheels');  // insightface without a compiler: build/wheel.mjs
// uv installs Python and the packages. The app fetches its own copy: one version, checked against the checksum its
// makers publish, kept in the app's folder. Nothing is added to the PATH or to a shell profile.
const UV = { version: '0.13.15', size: '15 MB', files: {
  'darwin-arm64': ['uv-aarch64-apple-darwin.tar.gz', 'fd5de59c5e2bb987ee79ecfc4176973a0ad0befa8a8833e2dbf09a17678a6c21'],
  'win32-x64': ['uv-x86_64-pc-windows-msvc.zip', 'acd56d3aa1f34368c52f7f5d3230abdf3e17f43247c396c0096821f5219b5c6c'],
} };
const uvFile = () => UV.files[`${process.platform}-${process.arch}`];
const uvDir = () => data(`uv-${UV.version}`);
const ownUv = () => path.join(uvDir(), WIN ? 'uv.exe' : 'uv');
// What a child gets of this program's surroundings: none of the person's own Python or uv settings, which would change what runs.
const env = (more) => ({ ...Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^(PYTHONHOME|PYTHONPATH|PYTHONSTARTUP|UV_.*)$/i.test(k))), PATH, ...more });
// everything uv does stays in the app's folder
const uvEnv = () => env({ UV_PYTHON_INSTALL_DIR: data('python'), UV_PYTHON_BIN_DIR: data('python-bin'), UV_CACHE_DIR: data('uv-cache'),
  UV_MANAGED_PYTHON: '1', UV_NO_CONFIG: '1', UV_PYTHON_INSTALL_REGISTRY: '0', NO_COLOR: '1' });
const ownPython = () => path.join(envDir(), WIN ? 'Scripts' : 'bin', WIN ? 'python.exe' : 'python');

let win, engine = null, working = false, quitting = false, installing = null, PATH = process.env.PATH || '';
let update = { state: 'off' }, updater = null;  // off: a development copy, which does not update itself
const asked = [];  // tests only: every question the app put to the person, answered yes unless asked.refuse is set

protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true } }]);

// ---- tools are found the way a terminal finds them: an app started from the Dock gets a bare PATH
async function findPath() {
  if (DEV && process.env.FACESWAPPER_APP_PATH) { PATH = process.env.FACESWAPPER_APP_PATH; return; }  // tests: a machine with nothing installed
  const homeDir = os.homedir();
  const extra = WIN
    ? [path.join(homeDir, '.local', 'bin'), path.join(process.env.LOCALAPPDATA || '', 'Microsoft', 'WinGet', 'Links')]
    : [path.join(homeDir, '.local', 'bin'), '/opt/homebrew/bin', '/usr/local/bin'];
  let fromShell = '';
  if (!WIN) {
    fromShell = await new Promise((done) => execFile(process.env.SHELL || '/bin/zsh', ['-ilc', 'printf "__P__%s__P__" "$PATH"'],
      { timeout: 5000, encoding: 'utf8' }, (_e, out) => done((/__P__(.*)__P__/s.exec(out || '') || [])[1] || '')));
  }
  PATH = [...new Set([...fromShell.split(path.delimiter), ...(process.env.PATH || '').split(path.delimiter), ...extra].filter(Boolean))].join(path.delimiter);
  found.clear();
}
const found = new Map();  // looked up on the disk every 5 s at most: the live picture passes through this process and must not wait
function which(cmd) {
  const hit = found.get(cmd);
  if (hit && Date.now() - hit.at < 5000) return hit.p;
  const p = lookFor(cmd);
  found.set(cmd, { p, at: Date.now() });
  return p;
}
function lookFor(cmd) {
  for (const dir of PATH.split(path.delimiter)) {
    for (const ext of WIN ? ['.exe', '.cmd', '.bat'] : ['']) {
      const p = path.join(dir, cmd + ext);
      try { if (fs.statSync(p).isFile()) return p; } catch { /* not here */ }
    }
  }
  return null;
}

// ---- the Python environment the engine runs in
const requirements = () => ['requirements.txt', 'requirements-cloud.txt'].map((f) => path.join(SHIPPED, f));
const nvidia = () => WIN && !!which('nvidia-smi');  // an NVIDIA card with its driver: the swap is slow on Windows without one
const gpuPackage = () => `onnxruntime-gpu[cuda,cudnn]==${(/^onnxruntime-gpu==([\d.]+)/m.exec(fs.readFileSync(requirements()[0], 'utf8')) || [])[1]}`;
function wanted() {  // what the environment must hold, as one word: it changes when an update needs other packages
  const h = crypto.createHash('sha256');
  for (const f of requirements()) h.update(fs.readFileSync(f));
  return h.digest('hex').slice(0, 16) + (nvidia() ? '+nvidia' : '');
}
const marker = () => path.join(envDir(), '.faceswapper');
function python() {
  try { if (fs.readFileSync(marker(), 'utf8') === wanted() && fs.existsSync(ownPython())) return ownPython(); } catch { /* not set up yet */ }
  if (process.env.FACESWAPPER_APP_NO_CHECKOUT) return null;  // tests: a machine with nothing installed
  const checkout = path.join(SHIPPED, 'venv', WIN ? 'Scripts' : 'bin', WIN ? 'python.exe' : 'python');
  return DEV && fs.existsSync(checkout) ? checkout : null;  // a checkout set up as the README says runs as it is
}
async function fetchUv() {
  const [name, sha256] = uvFile(), tmp = `${uvDir()}.tmp`, packed = path.join(tmp, name);
  try {
    const r = await net.fetch(`https://github.com/astral-sh/uv/releases/download/${UV.version}/${name}`);
    if (!r.ok) return { ok: false, error: `The download of uv answered ${r.status}.` };
    const file = Buffer.from(await r.arrayBuffer());
    if (crypto.createHash('sha256').update(file).digest('hex') !== sha256) return { ok: false, error: 'The download of uv is not the file expected. Nothing was installed.' };
    fs.rmSync(tmp, { recursive: true, force: true });
    fs.mkdirSync(tmp, { recursive: true });
    fs.writeFileSync(packed, file);
    // Windows' own tar (it reads zip files), by its full path: the tar that comes with Git, if it is first on the PATH, does not
    const unpacked = WIN ? await run(path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe'), ['-xf', packed, '-C', tmp])
      : await run('tar', ['-xzf', packed, '-C', tmp, '--strip-components', '1']);
    if (!unpacked.ok) return unpacked;
    fs.rmSync(packed);
    fs.rmSync(uvDir(), { recursive: true, force: true });
    fs.renameSync(tmp, uvDir());  // in place whole, or not at all: a download cut short is never taken for uv
    return unpacked;
  } catch (e) { return { ok: false, error: `Could not download uv: ${e.message}` }; } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
}
// What makes the environment, in order: each step as the words shown before the click, and what it runs.
// uv brings its own Python and only ready-made packages are taken: no Python and no compiler has to be on the machine.
function plan() {
  // ponytail: the app has its own uv for Apple-silicon Macs and 64-bit Windows; elsewhere one already installed is used
  const uv = fs.existsSync(ownUv()) || uvFile() ? ownUv() : which('uv');
  if (!uv) return [{ say: 'install uv first (https://docs.astral.sh/uv/): this app has no copy of it for your system', run: async () => ({ ok: false, error: 'uv is not installed.' }) }];
  if (!fs.existsSync(WHEELS) || !fs.readdirSync(WHEELS).some((f) => f.endsWith('.whl'))) {  // a checkout: the wheel is not in git
    return [{ say: 'first build the insightface wheel: run "npm run wheel" in the app folder (it needs uv), then open Setup again', run: async () => ({ ok: false, error: 'Run "npm run wheel" in the app folder first.' }) }];
  }
  const step = (...args) => ({ say: words([uv, ...args]), run: () => run(uv, args, uvEnv()) });
  // ponytail: the versions requirements.txt leaves open are whatever is newest on the day, as with the README's pip
  // install. If that ever breaks an install, ship a hash-pinned list per system (uv pip compile --generate-hashes).
  const install = ['pip', 'install', '--python', ownPython(), '--only-binary', ':all:'];
  return [
    ...(fs.existsSync(uv) ? [] : [{ say: `download uv ${UV.version} (${UV.size}) from github.com/astral-sh/uv into ${uvDir()}, and check it against its published checksum`, run: fetchUv }]),
    step('venv', '--python', PYTHON, '--managed-python', '--allow-existing', envDir()),
    step(...install, '--find-links', WHEELS, ...requirements().flatMap((f) => ['-r', f])),
    ...(nvidia() ? [step(...install, gpuPackage())] : []),
  ];
}
// measured on a Mac; the Windows figures are the sizes of the files it lists, not yet an install that was run
const sizes = () => (nvidia() ? 'about 2.4 GB to download, 1.6 GB of it the files for your NVIDIA card' : MAC ? 'about 700 MB to download, 2 GB on disk' : 'about 700 MB to download');
const words = (cmd) => cmd.map((a) => (/[\s|]/.test(a) ? `"${a}"` : a)).join(' ');
// what else the app can install, as the exact command it runs (shown before the click)
function fixes() {
  const brew = which('brew'), winget = which('winget');
  const pkg = (formula, id, cask) => (WIN ? winget && [winget, 'install', '-e', '--id', id, '--accept-source-agreements', '--accept-package-agreements']
    : brew && [brew, 'install', ...(cask ? ['--cask'] : []), formula]);
  return { ffmpeg: !which('ffmpeg') && pkg('ffmpeg', 'Gyan.FFmpeg'), obs: !obs() && pkg('obs', 'OBSProject.OBSStudio', true) };
}
const obs = () => fs.existsSync(MAC ? '/Applications/OBS.app' : path.join(process.env.ProgramFiles || 'C:\\Program Files', 'obs-studio'));

// run a command to its end, its output going line by line to the window
function run(cmd, args, its = env()) {
  return new Promise((done) => {
    const p = installing = spawn(cmd, args, { env: its, cwd: os.homedir(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    let tail = '';
    const say = () => {  // each stream its own unfinished line
      let part = '';
      return (b) => {
        tail = (tail + b).slice(-2000);
        const lines = (part + b).split(/\r\n|\n|\r/);
        part = lines.pop();
        for (const line of lines) if (line.trim()) win?.webContents.send('log', line);
      };
    };
    const end = (r) => { if (installing === p) installing = null; done(r); };
    p.stdout.on('data', say());
    p.stderr.on('data', say());
    p.on('error', (e) => end({ ok: false, error: e.message }));
    p.on('exit', (c) => end({ ok: c === 0, error: c === 0 ? null : tail.trim().split(/\r\n|\n|\r/).pop() || `exit ${c}` }));
  });
}

async function confirm(message, detail, button) {
  if (DRIVE) { asked.push({ message: String(message), detail: String(detail), button: String(button) }); return !asked.refuse; }
  const r = await dialog.showMessageBox(win, { type: 'question', buttons: [String(button), 'Cancel'], defaultId: 0, cancelId: 1, message: String(message), detail: String(detail) });
  return r.response === 0;
}

// ---- the engine
function startEngine() {
  // tests name a script of theirs in place of run.py: the same program, with a clip in place of the camera
  const cmd = python() && [python(), ...(DEV && process.env.FACESWAPPER_APP_ENGINE ? JSON.parse(process.env.FACESWAPPER_APP_ENGINE) : [code('run.py')]), '--engine'];
  if (!cmd || (engine && !engine.ended)) return;
  try {
    if (!DEV) shipCode();
    fs.mkdirSync(home(), { recursive: true });
  } catch (e) {  // a full disk, a folder in use: said in the window, and "Start it again" tries again
    engine = { child: null, door: null, lines: [e.message], ended: `could not be put in place (${e.code || e.message})`, asked: false };
    return;
  }
  const child = spawn(cmd[0], cmd.slice(1), { cwd: home(), windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],  // its input stays open: it stops when that closes
    // SKIP_AUTH: OpenCV neither asks macOS for the camera nor waits for the answer; the app has asked by then (cameraRefused)
    // INSIGHTFACE_ROOT: in a built app its models go into the app's folder too, not into ~/.insightface (modules/model_downloader.py)
    env: env({ QT_QPA_PLATFORM: 'offscreen', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1', OPENCV_AVFOUNDATION_SKIP_AUTH: '1',
      ...(DEV ? {} : { FACESWAPPER_INSIGHTFACE_ROOT: data('insightface') }) }) });
  // fetching: this start downloads a model (what the window says while it waits): the swap model is missing, or the engine says so below
  const mine = engine = { child, door: null, lines: [], ended: null, asked: false, fetching: !['inswapper_128.onnx', 'inswapper_128_fp16.onnx'].some((f) => fs.existsSync(code('models', f))) };  // either one will do (face_swapper.pre_check)
  const hear = () => {  // each stream its own unfinished line: a progress line of one must never swallow the door of the other
    let part = '';
    return (b) => {
      const lines = (part + b).split(/\r\n|\n|\r/);
      part = lines.pop();
      for (const line of lines) {
        const door = /^ENGINE (http:\/\/127\.0\.0\.1:\d+\/[\w-]+)$/.exec(line);
        if (door) { mine.door = door[1]; continue; }  // never shown or kept in the log: it is the way in
        if (!line.trim() || line.includes('ENGINE http://')) continue;
        if (/^This plugin does not support|^qt\.qpa\./.test(line)) continue;  // Qt remarking that it has no screen
        mine.lines.push(line);
        if (/\bDownloading |downloading\.\.\./.test(line)) mine.fetching = true;  // modules/model_downloader.py: any model that turned out to be missing
        if (mine.lines.length > 200) mine.lines.shift();
      }
    };
  };
  child.stdout.on('data', hear());
  child.stderr.on('data', hear());
  child.stdin.on('error', () => {});
  child.on('error', (e) => { mine.ended = e.message; mine.door = null; });
  child.on('exit', (c) => { mine.ended = mine.asked ? 'closed' : `stopped (${c})`; mine.door = null; sweep(child.pid); });
}
// An engine that ends in order clears the copies of the models onnxruntime keeps in the temp folder for Apple's hardware
// (up to 1.4 GB); one that was killed or crashed leaves them. Their names carry its process number: onnxruntime-<id>-<pid>-<hex>.
function sweep(pid) {
  try {
    for (const f of MAC && pid ? fs.readdirSync(os.tmpdir()) : []) {
      if (f.startsWith('onnxruntime-') && f.split('.')[0].split('-').at(-2) === String(pid)) fs.rmSync(path.join(os.tmpdir(), f), { recursive: true, force: true });
    }
  } catch { /* the temp folder is the system's to clear in the end */ }
}
// The copy the packaged app runs: replaced when the app is another build; the models beside it stay.
function shipCode() {
  const stamp = code('.version');
  // the version and the time the app's own files were packed: two builds with one version number are told apart
  const want = `${app.getVersion()} ${fs.statSync(path.join(process.resourcesPath, 'app.asar')).mtimeMs}`;
  let have = '';
  try { have = fs.readFileSync(stamp, 'utf8'); } catch { /* first start */ }
  if (have === want) return;
  for (const part of ['modules', 'locales']) fs.rmSync(code(part), { recursive: true, force: true });  // no file an update dropped stays behind
  fs.cpSync(SHIPPED, code(), { recursive: true, filter: (from) => from !== WHEELS });  // the wheels are installed from where they are
  fs.writeFileSync(stamp, want);
}
async function ask(what, body) {
  const mine = engine;
  if (!mine?.door) throw new Error('The engine is not running. Open Setup to start it.');
  // a look at the state is answered at once or not at all; a click may take as long as the engine needs (a key is checked with Reactor)
  const r = await fetch(`${mine.door}/${what}`, body ? { method: 'POST', body: JSON.stringify(body) } : { signal: AbortSignal.timeout(5000) });
  const said = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(said.error || `The engine answered ${r.status}.`);
  // a click is answered with the state after it: newer than the last look, so it is the one kept (engineState)
  if (what === 'call' && said?.licence && mine === engine) Object.assign(mine, { lastS: said, misses: 0 });
  return said;
}
// The engine's state for the page. One answer that fails or comes late (over 5 s) must not draw a window with no
// engine in it: the locked dialog would go and the keyboard with it. The last good answer of this engine process (to
// a look, or to a click: ask) is used in its place, for at most three failed asks in a row; a restarted engine is a
// new object and starts with none.
const MISSES_KEPT = 3;
async function engineState() {
  const mine = engine;
  try {
    const s = await ask('state');
    if (mine === engine) Object.assign(mine, { lastS: s, misses: 0 });
    return s;
  } catch {
    if (mine !== engine || !mine?.door || !mine.lastS) return null;
    mine.misses = (mine.misses || 0) + 1;
    return mine.misses <= MISSES_KEPT ? mine.lastS : null;
  }
}
// Asked to stop, the engine lets the camera go and ends a paid cloud session first. Killed only if it does not answer.
async function endEngine() {
  const e = engine;
  if (!e || e.ended) return;
  e.asked = true;
  const gone = new Promise((done) => e.child.once('exit', done));
  ask('call', { do: 'quit' }).catch(() => {});
  e.child.stdin.end();  // the same request the other way: the only one it hears while it is still loading
  await Promise.race([gone, new Promise((done) => setTimeout(done, QUIT_WAIT_MS))]);
  if (!e.ended) e.child.kill();
}

// macOS asks once whether this app may use the camera; the engine, started by the app, is covered by the answer.
async function cameraRefused() {
  if (!MAC || DRIVE) return '';
  let status = systemPreferences.getMediaAccessStatus('camera');
  if (status === 'not-determined') status = (await systemPreferences.askForMediaAccess('camera')) ? 'granted' : 'denied';
  // after a no, macOS does not ask again, and a yes given in System Settings only counts for an app started after it
  return status === 'granted' ? '' : 'macOS is not letting faceswapper use the camera. Allow it under System Settings, Privacy & Security, Camera (Setup has a button for it), then quit faceswapper and open it again.';
}

// ---- updates: as ezv does it. A release build asks GitHub whether there is a newer release, downloads it and says so;
// it is installed when the person presses "Restart to update" or next quits, never in the middle of something.
function updates() {
  if (DEV || !fs.existsSync(path.join(process.resourcesPath, 'app-update.yml'))) return;
  // ponytail: opened from the disk image or from Downloads, macOS runs the app from a read-only place and no update can
  // be installed: said in About, with what to do. app.moveToApplicationsFolder() could offer to do it for the person.
  if (MAC && !app.isInApplicationsFolder()) { update = { state: 'place' }; return; }
  updater = require('electron-updater').autoUpdater;
  updater.logger = null;
  const say = (s) => { update = s; win?.webContents.send('update', s); };
  updater.on('checking-for-update', () => say({ state: 'checking' }));
  updater.on('update-not-available', () => say({ state: 'latest' }));
  updater.on('update-available', (i) => say({ state: 'downloading', version: i.version, percent: 0 }));
  updater.on('download-progress', (p) => { const percent = Math.floor(p.percent); if (percent !== update.percent) say({ ...update, percent }); });
  updater.on('update-downloaded', (i) => say({ state: 'ready', version: i.version }));
  updater.on('error', (e) => say({ state: 'failed', error: String(e?.message || e).split('\n')[0].slice(0, 200) }));
  updater.check = () => { if (!['checking', 'downloading', 'ready'].includes(update.state)) updater.checkForUpdates().catch(() => {}); };
  setTimeout(updater.check, 8000);
  setInterval(updater.check, 4 * 3600000);
}

// The page's clicks run one at a time, in the order they were made: a start reads the state, asks its question and
// clicks, and no other click may slip in between (the engine checks what was agreed as well).
let line = Promise.resolve();
const inLine = (fn) => (...a) => { const turn = line.then(() => fn(...a)); line = turn.catch(() => {}); return turn; };

const handlers = {
  // everything the page draws: the app's own part here, the engine's under `s` (modules/engine.py, _look)
  async state() {
    const s = engine?.door ? await engineState() : null;
    const f = fixes();
    return {
      app: app.getVersion(), mac: MAC, win: WIN, about: ABOUT, update, working, data: data(),
      setup: { ready: !!python(), plan: plan().map((step) => step.say), size: sizes(), nvidia: nvidia(),
        ffmpeg: !!which('ffmpeg'), obs: obs(), fixes: Object.fromEntries(Object.entries(f).map(([k, v]) => [k, v ? words(v) : null])) },
      engine: engine && { on: !engine.ended, ended: engine.ended, fetching: !!engine.fetching, lines: engine.lines.slice(-6) },
      s,
    };
  },
  // one click on the engine. A start that costs money says its price first, here, where the page cannot skip it.
  async call(what, args = {}) {
    if (!CLICKS.has(what)) throw new Error(`not something this app does: ${what}`);
    const said = { do: what };
    for (const key of ['name', 'value', 'paths', 'path']) if (key in Object(args)) said[key] = args[key];
    if (what === 'start') {
      const { cloud } = await ask('state');
      if (cloud.model) {
        if (!(await confirm(`Start the cloud model for about $${cloud.per_minute.toFixed(2)} a minute?`,
          `${cloud.name} at Reactor replaces the whole person, and is paid by you from your own Reactor account, from the moment a machine is ready until you click Stop. `
          + `It stops by itself after ${cloud.minutes} minutes: about $${(cloud.per_minute * cloud.minutes).toFixed(2)} at most for this start. `
          + 'Your camera video and face photo are sent to Reactor while it is on.', 'Start and pay'))) return null;  // nothing changed
        Object.assign(said, { cloud: cloud.model, minutes: cloud.minutes });  // what was agreed to: the engine starts nothing else
      }
      const refused = await cameraRefused();
      if (refused) throw new Error(refused);
    }
    return ask('call', said);
  },
  // a file dialog, then the click with what was chosen
  async choose(what) {
    const filters = [{ name: 'Photos', extensions: PHOTOS }, { name: 'Videos', extensions: VIDEOS }];
    if (what === 'photos' || what === 'target') {
      const r = DRIVE ? { filePaths: asked.files || [] } : await dialog.showOpenDialog(win, what === 'photos'
        ? { title: 'Choose a face photo (or two or three of the same person)', properties: ['openFile', 'multiSelections'], filters: filters.slice(0, 1) }
        : { title: 'Choose the photo or video to swap a face in', properties: ['openFile'], filters: [{ name: 'Photos and videos', extensions: [...PHOTOS, ...VIDEOS] }] });
      if (!r.filePaths?.length) return null;
      return ask('call', what === 'photos' ? { do: 'photos', paths: r.filePaths } : { do: 'target', path: r.filePaths[0] });
    }
    if (what !== 'save') throw new Error('nothing to choose for that');
    const { target } = await ask('state');
    const video = VIDEOS.includes(path.extname(target).slice(1).toLowerCase());
    const r = DRIVE ? { filePath: asked.save } : await dialog.showSaveDialog(win, { title: 'Save the swapped file as',
      defaultPath: path.join(app.getPath(video ? 'videos' : 'pictures'), video ? 'swapped.mp4' : 'swapped.png'), filters: [filters[video ? 1 : 0]] });
    return r.filePath ? ask('call', { do: 'save', path: r.filePath }) : null;
  },
  // Python and the packages, by itself: asked once, with every step it will take
  async setup() {
    if (working) return { ok: false, error: 'Something is being installed already.' };
    working = true;  // from before the question: a second click cannot start a second install beside this one
    let r = { ok: true };
    try {
      const todo = plan();
      if (!(await confirm('Install what faceswapper needs?', `This is done on your computer, in this order:\n\n${todo.map((step) => step.say).join('\n\n')}\n\n`
        + `Python and the packages go into the app's own folder (${data()}): ${sizes()}. Nothing else on your computer is changed.`, 'Install'))) return { ok: false, error: 'Not installed: you said no.' };
      for (const step of todo) {
        win?.webContents.send('log', `> ${step.say}`);
        r = await step.run();
        if (!r.ok) break;
      }
      if (r.ok) {
        fs.writeFileSync(marker(), wanted());
        fs.rmSync(data('uv-cache'), { recursive: true, force: true });  // the downloads: unpacked into the environment by now
      }
    } catch (e) { r = { ok: false, error: e.message }; } finally { working = false; }
    if (r.ok) startEngine();
    return r;
  },
  async fix(name) {
    const cmd = fixes()[name];
    if (!cmd || working) return { ok: false, error: 'Nothing to run for that here.' };
    working = true;
    try {
      if (!(await confirm('Run this on your computer?', words(cmd), 'Run it'))) return { ok: false, error: 'Not run: you said no.' };
      win?.webContents.send('log', `> ${words(cmd)}`);
      return await run(cmd[0], cmd.slice(1));
    } finally { working = false; await findPath(); }
  },
  // the engine again: after it stopped, or so that it finds what was just installed (ffmpeg)
  async restart() {
    await endEngine();
    engine = null;
    startEngine();
    return true;
  },
  async open(what) {
    if (what === 'data') return shell.openPath(data());
    if (what === 'camera') return shell.openExternal(MAC ? 'x-apple.systempreferences:com.apple.preference.security?Privacy_Camera' : 'ms-settings:privacy-webcam');
    // "Get a code" and "Help": the two addresses in the engine's licence state (modules/licence.py, BUY and HELP), never
    // one the page names, and only on these two sites
    if (what === 'buy' || what === 'help') {
      const url = (await ask('state').catch(() => engine?.lastS ?? null))?.licence?.[what];
      if (typeof url === 'string' && url.length < 500 && /^https:\/\/(chronic\.ro|github\.com)\/[^\s\\]*$/.test(url)) await shell.openExternal(url);
      return;
    }
    const url = Object.hasOwn(ABOUT.links, what) ? ABOUT.links[what] : '';  // only the links the app ships with
    if (/^https:\/\//.test(url)) await shell.openExternal(url);
  },
  async update(what) {
    if (what === 'check') updater?.check();
    if (what === 'install' && update.state === 'ready') {
      await endEngine();  // first: the Windows installer closes the app within seconds, and would cut the engine's own ending short
      updater.quitAndInstall(true, true);
    }
    return update;
  },
};

app.whenReady().then(async () => {
  protocol.handle('app', (req) => {
    const name = decodeURIComponent(new URL(req.url).pathname).slice(1);
    // live/stream is the live picture, live/photo/source the face photo: fetched from the engine here, so the page never
    // learns the engine's address or the word that opens it. The answer is passed on as it is: wrapped in another one,
    // the engine would not be told when the page lets go of the picture.
    if (Object.hasOwn(SEEN, name)) return engine?.door ? net.fetch(`${engine.door}/${SEEN[name]}`).catch(() => new Response('', { status: 503 })) : new Response('', { status: 503 });
    if (!PAGE.has(name)) return new Response('not found', { status: 404 });
    return new Response(fs.readFileSync(path.join(__dirname, name)), { headers: { 'content-type': TYPES[path.extname(name)], 'cache-control': 'no-store' } });
  });
  for (const name of ['call', 'choose']) handlers[name] = inLine(handlers[name]);
  for (const [name, fn] of Object.entries(handlers)) ipcMain.handle(name, (_e, ...a) => fn(...a));
  // The page asks for nothing of the computer itself: the camera is the engine's. Electron would say yes to anything.
  session.defaultSession.setPermissionRequestHandler((_contents, _permission, answer) => answer(false));
  session.defaultSession.setPermissionCheckHandler(() => false);

  await findPath();
  win = new BrowserWindow({
    width: 1240, height: 800, minWidth: 980, minHeight: 620, backgroundColor: '#0b0d12', show: !process.env.FACESWAPPER_APP_HIDE,
    titleBarStyle: MAC ? 'hiddenInset' : 'default', autoHideMenuBar: true,
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true, spellcheck: false, backgroundThrottling: false },
  });
  win.webContents.on('will-navigate', (e) => e.preventDefault());
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.on('closed', () => { win = null; });
  startEngine();
  await win.loadURL('app://faceswapper/index.html');
  updates();
  if (DRIVE) require(DRIVE)(win, app, asked, { engine: () => engine });
});

app.on('window-all-closed', () => app.quit());
app.on('before-quit', (e) => {
  installing?.kill();  // an install is not left running behind a closed app; Setup starts it over
  if (quitting || !engine || engine.ended) return;
  e.preventDefault();  // not before the engine has let the camera go and ended a paid session
  quitting = true;
  endEngine().finally(() => app.quit());
});
