// The app, end to end: the real window, the real engine and models, and a recorded clip in place of the camera.
//   npm run wheel                 (once: the insightface wheel the install scenarios name)
//   node test/e2e.mjs <clip.mp4 of one person facing the camera> <face photo>
// No camera is switched on, nothing is paid, no key is read or sent. Screenshots land in $FACESWAPPER_APP_SHOTS or a temp folder.
// It needs the clip, the photo and a set-up checkout (../venv, as the README says), and says so when one is missing.
// With FACESWAPPER_APP_E2E_INSTALL=1 it also installs for real, as on a computer with nothing set up: it downloads
// about 700 MB into a temp folder (deleted afterwards) and swaps a face with what it installed. Needs wheels/ (npm run wheel).
// With FACESWAPPER_APP_E2E_SMOKE=1 (the "app" workflow: a clean Windows and a clean Mac machine) it needs no clip, no photo and
// no checkout's venv: the app installs everything, downloads the models, starts the real engine, and quits. No camera is opened.
// The licence server is always the test's own (licence_stand_in.mjs, on this computer, with a key pair made for the run), and
// the licence file is one in the test's folder: no run of this test asks the real server or reads this computer's licence.
// Every scenario has an hour of trial; "trial" has a few seconds, runs them out during Live and unlocks with a code,
// "again" starts the app once more to find it still unlocked, and "down" has a server that grants no seconds at all
// (the first start waits for them and swaps nothing, Try again, a file save that stops and saves nothing).
// The run as it is done on the owner's Mac, with a hidden window and no keychain:
//   cd app && FACESWAPPER_APP_SHOTS=<folder> PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring node test/e2e.mjs <clip> <photo>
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
// the licence server: the stand-in, in a process of its own (the scenarios below wait for the app with spawnSync)
const standIn = spawn(process.execPath, [path.join(here, 'licence_stand_in.mjs'), '15'], { stdio: ['pipe', 'pipe', 'inherit'] });
const heard = [];  // its first line, then one per request it answered
standIn.stdout.setEncoding('utf8');
let part = '';
standIn.stdout.on('data', (b) => { const lines = (part + b).split('\n'); part = lines.pop(); for (const l of lines) heard.push(JSON.parse(l)); });
for (const t = Date.now(); !heard.length; await new Promise((done) => setTimeout(done, 50))) {
  if (Date.now() - t > 10000 || standIn.exitCode !== null) { console.log('e2e FAILED: the licence stand-in did not start'); process.exit(1); }
}
const licence = heard[0];
const answered = async (trial) => { await new Promise((done) => setTimeout(done, 300)); return heard.slice(1).filter((h) => h.trial === trial).length; };
// home: the app's data folder, which holds the licence file too (as the real one is in the app's folder); trial: long or short
const env = (name, more = {}, { home = name, trial = 'long' } = {}) => {
  const e = { ...process.env, FACESWAPPER_APP_DATA: path.join(tmp, home), FACESWAPPER_APP_DRIVE: path.join(here, 'drive.js'), FACESWAPPER_APP_HIDE: '1',
    FACESWAPPER_APP_SHOTS: shots, FACESWAPPER_APP_SCENARIO: name,
    PYTHON_KEYRING_BACKEND: 'keyring.backends.null.Keyring', ...more };  // the engine never opens this computer's keychain
  const stand = JSON.stringify({ server: `${licence.url}/${trial}`, keys: [licence.key], file: path.join(tmp, home, 'licence.json') });
  e.FACESWAPPER_APP_ENGINE = JSON.stringify([path.join(here, 'engine_with_clip.py'), stand, ...(smoke ? [] : [clip])]);
  if (!smoke) e.FACESWAPPER_APP_FACE = face;
  delete e.REACTOR_API_KEY;  // never a real key in this test
  return e;
};
const said = (out) => (out || '').split('\n').filter((l) => l.startsWith('e2e')).join('\n');
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };
const gone = async (pid, ms) => { for (const t = Date.now(); Date.now() - t < ms;) { if (!alive(pid)) return true; await new Promise((r) => setTimeout(r, 250)); } return !alive(pid); };
// the test's app-data folders (up to 2 GB after an install) go when it ends; the screenshots stay
const tidy = () => {
  standIn.kill();
  for (const name of ['use', 'early', 'crash', 'fresh', 'install', 'smoke', 'trial', 'down']) if (name !== 'install' || process.env.FACESWAPPER_APP_E2E_INSTALL !== 'keep') try { fs.rmSync(path.join(tmp, name), { recursive: true, force: true, maxRetries: 20, retryDelay: 500 }); } catch { /* Windows: an engine that is still ending holds its files */ }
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
  if (!(await answered('long'))) fail('the engine never asked the licence stand-in');
  console.log('e2e ✓ the licence was asked of the stand-in on this computer, not of a real server');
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

// 3a. a licence server that grants no seconds: nothing is swapped, nothing is saved, and nothing is counted
r = spawnSync(electron, [path.join(here, '..')], { env: env('down', {}, { trial: 'down' }), encoding: 'utf8', timeout: 300000 });
console.log(said(r.stdout));
if (r.status !== 0) fail('a licence server that grants nothing', r.stderr);
pid = +(/e2e engine pid (\d+)/.exec(r.stdout) || [])[1];
if (!pid || !(await gone(pid, 5000))) fail(`the engine (${pid}) is still running after the app quit`);
if (left(pid).length) fail(`the engine left ${left(pid).length} model copies in the temp folder`);
await answered('down');  // the stand-in's lines, read once spawnSync lets this process listen again
const down = heard.slice(1).filter((h) => h.trial === 'down');
if (down.some((h) => h.grant > 0) || down.filter((h) => h.answer === 'failed').length < 2) fail(`the server that grants nothing was asked: ${JSON.stringify(down)}`);
console.log(`e2e ✓ that server was asked for seconds ${down.filter((h) => h.answer === 'failed').length} times (Live, the save) and granted none`);

// 3b. a trial of a few seconds runs out during Live; a wrong code, then the right one; then the app again, still unlocked
r = spawnSync(electron, [path.join(here, '..')], { env: env('trial', { FACESWAPPER_APP_CODE: licence.code }, { trial: 'short' }), encoding: 'utf8', timeout: 600000 });
console.log(said(r.stdout));
if (r.status !== 0) fail('the trial', r.stderr);
pid = +(/e2e engine pid (\d+)/.exec(r.stdout) || [])[1];
if (!pid || !(await gone(pid, 5000))) fail(`the engine (${pid}) is still running after the app quit`);
if (!fs.existsSync(path.join(tmp, 'trial', 'licence.json'))) fail('the code was accepted, but no licence file was written');
const before = await answered('short');
r = spawnSync(electron, [path.join(here, '..')], { env: env('again', {}, { home: 'trial', trial: 'short' }), encoding: 'utf8', timeout: 300000 });
console.log(said(r.stdout));
if (r.status !== 0) fail('the start after the code', r.stderr);
if ((await answered('short')) !== before) fail('started again with a good licence file, the engine still asked the licence server');
console.log('e2e ✓ started again, the licence file alone unlocked it: the licence server was not asked');
pid = +(/e2e engine pid (\d+)/.exec(r.stdout) || [])[1];
if (!pid || !(await gone(pid, 5000))) fail(`the engine (${pid}) is still running after the app quit`);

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
