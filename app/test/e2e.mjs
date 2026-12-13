// The app, end to end: the real window, the real engine and models, and a recorded clip in place of the camera.
//   npm run wheel                 (once: the insightface wheel the install scenarios name)
//   node test/e2e.mjs <clip.mp4 of one person facing the camera> <face photo>
// No camera is switched on, nothing is paid, no key is read or sent. Screenshots land in $FACESWAPPER_APP_SHOTS or a temp folder.
// It needs the clip, the photo and a set-up checkout (../venv, as the README says), and says so when one is missing.
// With FACESWAPPER_APP_E2E_INSTALL=1 it also installs for real, as on a computer with nothing set up: it downloads
// about 700 MB into a temp folder (deleted afterwards) and swaps a face with what it installed. Needs wheels/ (npm run wheel).
// With FACESWAPPER_APP_E2E_SMOKE=1 (the "app" workflow: a clean Windows and a clean Mac machine) it needs no clip, no photo and
// no checkout's venv: the app installs everything, downloads the models, starts the real engine, and quits. No camera is opened.
import { spawn, spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const here = import.meta.dirname;
const [clip, face] = process.argv.slice(2).map((p) => path.resolve(p));
const python = path.join(here, '../../venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const wheels = path.join(here, '../wheels');
const smoke = !!process.env.FACESWAPPER_APP_E2E_SMOKE;
const missing = [[clip, 'a clip (first argument)'], [face, 'a face photo (second argument)'], [python, "the checkout's venv"], [wheels, 'wheels/ (npm run wheel)']]
  .slice(smoke ? 3 : 0).filter(([p]) => !p || !fs.existsSync(p)).map(([, what]) => what);
if (missing.length) {  // not a pass: nothing was tested
  console.log(`e2e NOT RUN. Missing: ${missing.join(', ')}.\nUsage: npm test -- <clip.mp4 of one person facing the camera> <face photo>`);
  process.exit(1);
}
const electron = createRequire(import.meta.url)('electron');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'faceswapper-app-e2e-'));
const shots = process.env.FACESWAPPER_APP_SHOTS || path.join(tmp, 'shots');
fs.mkdirSync(shots, { recursive: true });
const env = (name, more = {}) => {
  const e = { ...process.env, FACESWAPPER_APP_DATA: path.join(tmp, name), FACESWAPPER_APP_DRIVE: path.join(here, 'drive.js'), FACESWAPPER_APP_HIDE: '1',
    FACESWAPPER_APP_SHOTS: shots, FACESWAPPER_APP_SCENARIO: name,
    PYTHON_KEYRING_BACKEND: 'keyring.backends.null.Keyring', ...more };  // the engine never opens this computer's keychain
  if (!smoke) Object.assign(e, { FACESWAPPER_APP_FACE: face, FACESWAPPER_APP_ENGINE: JSON.stringify([path.join(here, 'engine_with_clip.py'), clip]) });
  delete e.REACTOR_API_KEY;  // never a real key in this test
  return e;
};
const said = (out) => (out || '').split('\n').filter((l) => l.startsWith('e2e')).join('\n');
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };
const gone = async (pid, ms) => { for (const t = Date.now(); Date.now() - t < ms;) { if (!alive(pid)) return true; await new Promise((r) => setTimeout(r, 250)); } return !alive(pid); };
// the test's app-data folders (up to 2 GB after an install) go when it ends; the screenshots stay
const tidy = () => {
  for (const name of ['use', 'early', 'crash', 'fresh', 'install', 'smoke']) if (name !== 'install' || process.env.FACESWAPPER_APP_E2E_INSTALL !== 'keep') try { fs.rmSync(path.join(tmp, name), { recursive: true, force: true, maxRetries: 20, retryDelay: 500 }); } catch { /* Windows: an engine that is still ending holds its files */ }
  try { fs.rmdirSync(tmp); } catch { /* it holds the screenshots or the kept install */ }
};
// the copies of the models onnxruntime keeps in the temp folder on a Mac, by the engine that made them
const left = (pid) => fs.readdirSync(os.tmpdir()).filter((f) => f.startsWith('onnxruntime-') && f.includes(`-${pid}-`));
const fail = (why, err = '') => { console.log(`e2e FAILED: ${why}`); if (err) console.log(err.split('\n').slice(-15).join('\n')); tidy(); process.exit(1); };

// 0. on a clean machine: the app installs everything by itself, the real engine starts on it, the app quits and the engine with it
if (smoke) {
  const s = spawnSync(electron, [path.join(here, '..')], { env: env('smoke', { FACESWAPPER_APP_NO_CHECKOUT: '1', FACESWAPPER_ENGINE_STUCK_S: '420' }), encoding: 'utf8', timeout: 2400000 });
  console.log(said(s.stdout));
  if (s.status !== 0) fail(`the app on a clean machine (exit ${s.status}${s.error ? `, ${s.error.message}` : ''})`, `${s.stdout || ''}\n${s.stderr || ''}`);
  const engine = +(/e2e engine pid (\d+)/.exec(s.stdout) || [])[1];
  if (!engine || !(await gone(engine, 60000))) fail(`the engine (${engine}) is still running after the app quit`);
  if (left(engine).length) fail(`the engine left ${left(engine).length} model copies in the temp folder`);
  console.log('e2e ✓ after the app quit the engine is gone');
  tidy();
  console.log('e2e ok (a clean machine)');
  process.exit(0);
}

// 1. a whole session: three steps, the live picture, options, a paid start refused, stop, quit
let r = spawnSync(electron, [path.join(here, '..')], { env: env('use'), encoding: 'utf8', timeout: 600000 });
console.log(said(r.stdout));
if (r.status !== 0) fail('the session', r.stderr);
let pid = +(/e2e engine pid (\d+)/.exec(r.stdout) || [])[1];
if (!pid || !(await gone(pid, 5000))) fail(`the engine (${pid}) is still running after the app quit`);
console.log('e2e ✓ after the app quit the engine is gone');
if (left(pid).length) fail(`the engine left ${left(pid).length} model copies in the temp folder`);

// 1b. quit while the models are still loading: the engine ends at once, and still leaves no model copies behind
r = spawnSync(electron, [path.join(here, '..')], { env: env('early'), encoding: 'utf8', timeout: 300000 });
console.log(said(r.stdout));
pid = +(/e2e engine pid (\d+), quit while loading/.exec(r.stdout) || [])[1];
if (r.status !== 0 || !pid || !(await gone(pid, 5000))) fail(`quitting while the models load (engine ${pid})`, r.stderr);
if (left(pid).length) fail(`quit while loading, the engine left ${left(pid).length} model copies in the temp folder (over 1 GB each time)`);
console.log('e2e ✓ quit while the models load: the engine is gone and no model copies stay in the temp folder');

// 2. the app dies with the webcam on: the engine must not run on with nothing to stop it
const app = spawn(electron, [path.join(here, '..')], { env: env('crash') });
let out = '';
app.stdout.on('data', (b) => { out += b; });
for (const t = Date.now(); !/e2e live/.test(out);) {
  if (Date.now() - t > 300000 || app.exitCode !== null) { app.kill('SIGKILL'); fail('the webcam did not start', out); }
  await new Promise((done) => setTimeout(done, 300));
}
pid = +(/e2e engine pid (\d+)/.exec(out) || [])[1];
app.kill('SIGKILL');
if (!pid || !(await gone(pid, 50000))) { if (pid && alive(pid)) process.kill(pid); fail(`the engine (${pid}) ran on after the app was killed`); }
if (left(pid).length) fail(`the engine left ${left(pid).length} model copies in the temp folder after the app was killed`);
console.log('e2e ✓ the app killed with the webcam on: the engine stopped by itself, and left no model copies behind');

// 3. a computer with nothing set up: the app says what it will install, and installs nothing when told no
r = spawnSync(electron, [path.join(here, '..')], { env: env('fresh', { FACESWAPPER_APP_NO_CHECKOUT: '1' }), encoding: 'utf8', timeout: 120000 });
console.log(said(r.stdout));
if (r.status !== 0) fail('the first start', r.stderr);
if (fs.existsSync(path.join(tmp, 'fresh', 'env'))) fail('something was installed though the answer was no');

// 4. on request: the real install, through the Setup button, and a swap on what it installed
if (process.env.FACESWAPPER_APP_E2E_INSTALL) {
  const home = path.join(tmp, 'install');
  r = spawnSync(electron, [path.join(here, '..')], { env: env('install', { FACESWAPPER_APP_NO_CHECKOUT: '1' }), encoding: 'utf8', timeout: 1800000 });
  console.log(said(r.stdout));
  const own = path.join(home, 'env', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const left = fs.existsSync(home) ? fs.readdirSync(home).filter((f) => /^(env|python|uv)/.test(f)).sort().join(' ') : '';
  const version = fs.existsSync(own) ? spawnSync(own, ['-c', 'import modules, sys, insightface, onnxruntime; print(sys.version.split()[0], sys.prefix != sys.base_prefix, '
    + 'getattr(sys.modules.get("insightface.thirdparty.face3d.mesh.cython.mesh_core_cython"), "__file__", None) is None)'], { encoding: 'utf8', cwd: path.join(here, '../..') }).stdout.trim() : '';
  if (process.env.FACESWAPPER_APP_E2E_INSTALL === 'keep') console.log(`e2e kept: ${home}`);
  if (r.status !== 0) fail('the install', r.stderr);
  if (!/^env python uv-[\d.]+$/.test(left)) fail(`the app's folder holds "${left}", not its Python, its packages and its uv with the downloads cleared away`);
  if (!/^3\.12\.\d+ True True$/.test(version)) fail(`the environment is not uv's own Python 3.12 with the compiler-free insightface: ${version}`);
  console.log(`e2e ✓ installed into the app's own folder: Python ${version.split(' ')[0]}, the packages and uv; the downloads cleared away`);
  pid = +(/e2e engine pid (\d+)/.exec(r.stdout) || [])[1];
  if (!pid || !(await gone(pid, 5000))) fail(`the engine (${pid}) is still running after the app quit`);
}
tidy();
console.log(`e2e ok. Screenshots: ${shots}`);
