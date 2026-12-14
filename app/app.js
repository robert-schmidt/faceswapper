// The page: three steps on the left, the picture in the middle, every other option on the right when asked for.
// It knows nothing about swapping faces: it asks the engine (window.fsw.call → modules/engine.py) and draws what comes back.
// The options, their labels and their help lines are the Python window's own, so the two cannot say different things.
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const words = (e) => String(e?.message || e).replace(/^Error invoking remote method '[^']+': (Error: )?/, '');
const money = (n) => '$' + Number(n || 0).toFixed(2);
const tag = (s) => { let h = 0; for (const c of String(s)) h = (h * 31 + c.charCodeAt(0)) | 0; return (h >>> 0).toString(36); };  // a short name for a path: a new photo is fetched anew
const base = (p) => String(p).split(/[\\/]/).pop();

const ELSEWHERE = new Set(['cb_camera', 'sw_virtual_camera']);  // drawn with the three steps, not under More options
const S = { a: null, phase: 'loading', view: 'live', more: false, log: [], drawn: {}, turn: 0, starting: false, stopping: false, streaming: false, pic: 0 };

function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { t.hidden = true; }, 8000);
}
const text = (el, t) => { if (el.textContent !== t) el.textContent = t; };  // always as text: what the engine says is never HTML
// draws again only what changed: a menu that is open, or a box being typed in, is left alone
const fresh = (key, value) => { const j = JSON.stringify(value); if (S.drawn[key] === j) return false; S.drawn[key] = j; return true; };
const opt = (name) => S.a.s.options.find((o) => o.name === name);
// the model in use, in a few words: the face model on this computer, or the cloud model and its price
function modelName(s) {
  if (s.cloud.model) return `${s.cloud.name}, in the cloud, about ${money(s.cloud.per_minute)} a minute${s.cloud.next_start ? ', from the next start' : ''}`;
  const m = opt('cb_swap_model'), name = m.choices[m.value];
  return `${name === 'Auto' ? 'Automatic (inswapper_128)' : name}, on this computer`;
}
// the same button in the same corner of Setup, About and More options; Escape does the same
const closeX = (how) => `<button class="quiet icon close" ${how} aria-label="Close" title="Close (Esc)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg></button>`;

async function refresh() {
  const turn = S.turn, a = await fsw.state();
  if (turn !== S.turn) return;  // a click was answered meanwhile, with newer news
  S.a = a;
  draw();
  // The webcam is on and nobody reads its picture: the page or the app stood still for so long that the engine gave
  // up on the reader, and the picture would stay frozen. Seen twice in a row, it is asked for again.
  S.unwatched = a.s?.live && S.streaming && !a.s.watched ? (S.unwatched || 0) + 1 : 0;
  if (S.unwatched > 1) { S.unwatched = 0; $('#live').src = `live/stream?${Date.now()}`; }
}
// one click on the engine; its answer is the state after the click
async function call(what, args) {
  try {
    const s = await (what === 'photos?' || what === 'target?' || what === 'save?' ? fsw.choose(what.slice(0, -1)) : fsw.call(what, args));
    S.turn++;
    if (s && S.a) { S.a.s = s; draw(); }
    return s;
  } catch (e) { toast(words(e)); refresh().catch(() => {}); return null; }
}

function draw() {
  const a = S.a;
  document.body.classList.toggle('mac', a.mac);
  S.phase = !a.setup.ready ? 'setup' : a.s?.ready ? 'ready' : a.engine?.on ? 'loading' : 'stopped';
  if (S.phase === 'setup' && !S.offered) { S.offered = true; S.view = 'setup'; }  // a first start opens on what is missing
  drawSteps();
  drawStage();
  drawMore();
  drawSheet();
  drawLicence();
  update(a.update);
}

// ---- the three steps
function drawSteps() {
  const s = S.a.s, ready = S.phase === 'ready';
  const cam = ready && opt('cb_camera'), vc = ready && opt('sw_virtual_camera'), photos = ready ? s.photos : [];
  const paid = ready && s.cloud.model ? s.cloud.per_minute : 0, model = ready && modelName(s);
  if (!fresh('steps', [S.phase, photos, cam, vc, ready && s.live, paid, ready && s.can, S.starting, S.stopping, S.pic, model])) return;
  const steps = $('#steps'), had = steps.contains(document.activeElement) && document.activeElement;
  const focus = had && (had.id ? `#${had.id}` : had.dataset.set ? `[data-set=${had.dataset.set}]` : /^(start|stop)$/.test(had.dataset.act) ? '.go' : `[data-act=${had.dataset.act}]`);
  steps.innerHTML = `
    <section class="step${photos.length ? ' done' : ''}">
      <h2><b>1</b>Face photo</h2>
      <button class="photo" data-act="photos"${ready && s.can.photos ? '' : ' disabled'}>
        ${photos.length ? `<img src="live/photo/source?${tag(photos.join('|'))}-${S.pic}" alt="The face photo">` : '<i></i>'}
        <span><b>${photos.length > 1 ? `${photos.length} photos` : photos.length ? 'Change the photo' : 'Choose a face photo'}</b>${
          photos.length > 1 ? 'Their faces are averaged into one.' : photos.length ? esc(base(photos[0])) : 'or drop one here'}</span>
      </button>
      <p class="help">A clear photo of the face you want to wear. Two or three photos of the same person (front, turned left, turned right) look more like them.</p>
    </section>
    <section class="step${cam && cam.enabled ? ' done' : ''}">
      <h2><b>2</b><label for="camera">Camera</label></h2>
      <select id="camera" data-set="cb_camera"${cam && cam.enabled ? '' : ' disabled'}>${(cam ? cam.choices : ['']).map((c, i) =>
        `<option value="${i}"${cam && i === cam.value ? ' selected' : ''}>${esc(c)}</option>`).join('')}</select>
    </section>
    <section class="step${ready && s.live ? ' done' : ''}">
      <h2><b>3</b>${ready && s.live ? 'The webcam is on' : 'Start'}</h2>
      ${ready && s.live ? `<button class="go stop" data-act="stop"${S.stopping ? ' disabled' : ''}>${S.stopping ? 'Stopping…' : 'Stop'}${paid && !s.cloud.next_start ? '<small>ends the paid session</small>' : ''}</button>`
        : `<button class="go primary" data-act="start"${ready && s.can.start && !S.starting ? '' : ' disabled'}>${S.starting ? 'Starting…' : 'Start webcam'}${
          paid ? `<small>cloud model: about ${money(paid)} a minute</small>` : ''}</button>`}
    </section>
    ${vc ? `<div><label class="sw"><input type="checkbox" data-set="sw_virtual_camera"${vc.value ? ' checked' : ''}${vc.enabled ? '' : ' disabled'}><span>${esc(vc.label)}</span></label>
      <p class="help">${esc(vc.help)}</p></div>` : ''}
    ${model ? `<div class="model"><span>Model</span><b>${esc(model)}</b><button class="quiet" data-act="model" aria-label="Change the model">Change</button></div>` : ''}`;
  if (focus) (steps.querySelector(focus) || $('#stage')).focus();  // the keyboard stays where it was
}

// ---- the picture
function drawStage() {
  const a = S.a, s = a.s, ready = S.phase === 'ready', live = ready && s.live;
  const img = $('#live');
  // ponytail: read for as long as the webcam is on, also with the window minimized (about a tenth of one processor
  // core for pictures nobody sees). If that matters, main.js can tell the page when the window is minimized.
  if (live && !S.streaming) { img.src = `live/stream?${Date.now()}`; S.pictured = false; }  // every picture the engine makes, until it stops
  if (!live && S.streaming) img.removeAttribute('src');
  S.streaming = live;
  if (live && img.naturalWidth) S.pictured = true;
  // The first start of a run waits in the engine for the trial's first seconds (one answer of the licence server):
  // until a picture comes, the stage says why there is none. Once one came, "checking" (true for a moment at every
  // chunk) changes nothing here.
  const waiting = live && !S.pictured && !!s.licence?.checking;
  img.hidden = !live || waiting;
  $('#idle').hidden = live && !waiting;
  const say = (el, text) => { if (el.textContent !== text) el.textContent = el.title = text; };  // a screen reader is told once, not twice a second
  say($('#status'), ready ? s.status : '');
  $('#status').classList.toggle('on', live);
  say($('#hardware'), ready ? s.hardware : '');
  if (live && !waiting) return;
  const lines = a.engine?.lines || [];
  const idle = waiting ? ['<span class="busy"></span>Checking the licence…', 'The picture appears once the licence server has answered, in a moment.', '']
    : S.phase === 'setup' ?['faceswapper needs a one-time setup', 'It installs Python and its packages by itself, into its own folder.', '<button class="primary" data-view="setup">Open Setup</button>']
    : S.phase === 'loading' ? ['<span class="busy"></span>Getting ready', a.engine?.fetching ? 'Downloading models that are not on this computer yet (up to about 1 GB on a first start), then loading them.'
      : 'Loading the models, as at every start. Nothing is being downloaded.', `<pre>${esc(lines.at(-1) || '')}</pre>`]
    : S.phase === 'stopped' ? ['The engine is not running', a.engine ? `It ${esc(a.engine.ended)}. The last it said:` : 'It has not been started.',
      `<pre>${esc(lines.join('\n'))}</pre><button class="primary" data-act="restart">Start it again</button>`]
    : s.busy ? ['<span class="busy"></span>Swapping the file', 'The webcam can start again when the file is saved.', '']
    : !s.can.start ? ['No camera found', 'Plug in a camera, then quit faceswapper and open it again. A photo or video file can still be swapped under More options.', '']
    : s.photos.length ? ['Ready', 'Click Start webcam. Your picture with the new face appears here.', '']
    : ['Choose a face photo to begin', 'Your picture with the new face appears here.', ''];
  if (fresh('idle', idle)) $('#idle').innerHTML = `<h1>${idle[0]}</h1><p>${idle[1]}</p>${idle[2]}`;
}

// ---- more options: the engine's list, card by card
const fileTop = () => `<button class="target" data-act="target" id="target"></button>
  <div class="row"><button class="primary" data-act="save" id="save">Save the swapped file…</button>
    <button data-act="swap" id="swap" title="The face photo becomes the file to swap, and the other way round">Swap the two photos</button>
    <button data-act="random" id="random" title="A face photo of a person who does not exist, from thispersondoesnotexist.com">Try a random face</button></div>
  <p class="help">Uses the face photo of step 1. This is not the webcam: it makes a new file.</p><p class="note" id="file-note"></p>`;
const keyBox = () => `<p class="note" id="cloud-info"></p>
  <div id="cloud-key" class="field" hidden>
    <form id="key"><input name="key" type="password" autocomplete="off" placeholder="Paste your Reactor key here (it starts with rk_)" aria-label="Reactor key"><button>Check and save</button></form>
    <div class="row"><button type="button" data-link="reactor" title="Opens reactor.inc in your browser: create an account or sign in, click your user icon, open API Keys, create a key.">Get a key</button>
      <button type="button" class="quiet" data-act="forget" id="forget" title="Removes the saved key from this computer.">Forget the saved key</button></div>
    <p class="note" id="cloud-key-note"></p>
  </div>`;
function control(o) {
  if (o.kind === 'switch') {
    return `<div><label class="sw"><input type="checkbox" data-set="${esc(o.name)}"><span>${esc(o.label)}</span></label><p class="help">${esc(o.help)}</p></div>`;
  }
  const input = o.kind === 'menu' ? `<select data-set="${esc(o.name)}">${o.choices.map((c, i) => `<option value="${i}">${esc(c)}</option>`).join('')}</select>`
    : `<input type="range" data-set="${esc(o.name)}" min="${+o.min}" max="${+o.max}">`;
  return `<div class="field" data-field="${esc(o.name)}"><label class="field"><span>${esc(o.label)}</span>${input}</label>${o.help ? `<p class="help">${esc(o.help)}</p>` : ''}${
    o.name === 'cb_cloud' ? keyBox() : o.name === 'cb_cloud_minutes' ? '<p class="note" id="cloud-limit"></p>' : ''}</div>`;
}
function drawMore() {
  const panel = $('#more'), ready = S.phase === 'ready';
  panel.hidden = !(S.more && ready);
  $('#morebtn').disabled = !ready;
  $('#morebtn').setAttribute('aria-expanded', String(!panel.hidden));
  if (panel.hidden) return;
  const s = S.a.s, options = s.options.filter((o) => !ELSEWHERE.has(o.name));
  if (fresh('more', options.map((o) => [o.name, o.kind, o.card, o.label, o.help, o.choices, o.min, o.max]))) {
    const open = new Set([...panel.querySelectorAll('details[open]')].map((d) => d.dataset.card));
    const cards = [...new Set([opt('cb_cloud').card, ...options.map((o) => o.card)])];  // "Model" first
    panel.innerHTML = `<header><h2>More options</h2>${closeX('data-act="more"')}</header>
      <p class="help">Everything here is already on the setting that works best for most people. Each has a line saying what it does.</p>
      <button data-act="reset" id="reset">Back to recommended settings</button>
      ${cards.map((card, i) => {
        const mine = options.filter((o) => o.card === card), names = mine.map((o) => o.name);
        return `<details class="card" data-card="${esc(card)}"${open.has(card) || (!open.size && i === 0) ? ' open' : ''}>
          <summary>${esc(card)}</summary><div><p class="note" data-note hidden></p>${names.includes('sw_keep_fps') ? fileTop() : ''}${mine.map(control).join('')}</div></details>`;
      }).join('')}`;
    delete S.drawn.target;
    delete S.drawn.keynote;
  }
  for (const o of options) {
    const el = $(`[data-set="${o.name}"]`, panel);
    if (!el) continue;
    el.disabled = !o.enabled;
    if (el.matches(':active')) continue;  // being dragged, or a menu being opened
    if (o.kind === 'switch') el.checked = o.value; else if (el.value !== String(o.value)) el.value = String(o.value);
  }
  $('#reset').disabled = !s.can.reset;
  // what of a card a cloud model does not use, in the window's words; nothing while the swap is on this computer
  for (const card of panel.querySelectorAll('details.card')) {
    const note = $('[data-note]', card), text = s.notes?.[card.dataset.card] || '';
    if (note.textContent !== text) note.textContent = text;
    note.hidden = !text;
  }
  // the cloud model: what it does and costs, the key, the limit, in the engine's words
  const cloud = s.cloud, key = $('#key');
  $('#cloud-info').textContent = cloud.info;
  $('#cloud-key').hidden = !cloud.model;
  $('[data-field=cb_cloud_minutes]').hidden = !cloud.model;
  $('[data-field=cb_swap_model]').hidden = !!cloud.model;  // a face model of this computer
  $('#cloud-key-note').textContent = cloud.key_note;
  $('#cloud-limit').textContent = cloud.limit_note;
  for (const el of key.elements) el.disabled = !cloud.key_open;
  $('#forget').disabled = !s.can.forget;
  if (fresh('keynote', cloud.key_note) && /^Reactor accepts the key/.test(cloud.key_note)) key.key.value = '';  // kept until then, to correct a slip
  // a photo or video file in place of the webcam
  const t = s.target;
  if (fresh('target', t)) {
    $('#target').innerHTML = `${t ? `<img src="live/photo/target?${tag(t)}" alt="">` : '<i></i>'}<span><b>${t ? esc(base(t)) : 'Choose a photo or video'}</b>${t ? 'Click to choose another' : 'or drop one here'}</span>`;
  }
  $('#target').disabled = !s.can.target;
  $('#save').disabled = !s.can.save || !t || !s.photos.length;
  $('#swap').disabled = !s.can.swap || !t || !s.photos.length;
  $('#random').disabled = !s.can.random;
  $('#file-note').textContent = s.busy ? `Working on the file. ${s.status}` : !s.ffmpeg ? 'Video files need ffmpeg, which this computer does not have: see Setup. Photos work without it.' : '';
}

// ---- setup and about: a sheet over the picture
const UPDATE = {
  checking: () => 'Looking for a newer version.',
  latest: () => 'This is the newest version.',
  downloading: (u) => `Version ${u.version} is downloading: ${u.percent}%.`,
  ready: (u) => `Version ${u.version} is downloaded. It is installed when the app next starts.`,
  failed: (u) => `Could not look for a newer version just now. ${u.error || ''}`,
  place: () => 'faceswapper updates itself once it is in the Applications folder: drag it there and open it again.',
};
function update(u) {
  $('#update').hidden = u.state !== 'ready';
  const line = $('#updates');
  if (line && fresh('updates', u)) line.innerHTML = updateLine();  // its buttons are not rebuilt under a finger
}
function updateLine() {
  const u = S.a.update;
  if (!UPDATE[u.state]) return '';
  return `<span>${esc(UPDATE[u.state](u))}</span>${u.state === 'ready' ? '<button class="primary" data-act="update">Restart to update</button>'
    : u.state === 'latest' || u.state === 'failed' ? '<button class="quiet" data-act="checkUpdate">Look again</button>' : ''}`;
}
function setupSheet() {
  const a = S.a, u = a.setup, off = a.working ? ' disabled' : '';
  const row = (cls, name, note, button = '') => `<li class="${cls}"><b>${esc(name)}</b><span>${esc(note)}</span>${button}</li>`;
  const extra = (name, link) => (u.fixes[name] ? `<button data-fix="${name}" title="Runs: ${esc(u.fixes[name])}"${off}>Install</button>` : `<button class="quiet" data-link="${link}">How to install</button>`);
  return `<div class="sheet-view">
    <h1>Setup</h1>
    ${u.ready ? '' : '<p class="lead">faceswapper needs Python and a set of packages. It installs them by itself, into its own folder, and changes nothing else on your computer.</p>'}
    <section><h2>What faceswapper needs</h2>
      <ul class="needs">
        ${row(u.ready ? 'ok' : 'miss', 'Python and packages', u.ready ? 'installed' : `not installed yet: ${u.size}`,
          u.ready ? '' : `<button class="primary" data-act="setup" title="Runs: ${esc(u.plan.join('  ;  '))}"${off}>${a.working ? 'Installing…' : 'Install'}</button>`)}
        ${row(a.s?.ready ? 'ok' : u.ready ? 'miss' : 'opt', 'The models', a.s?.ready ? 'in place' : 'about 1 GB, downloaded by itself when the engine first starts')}
        ${row(a.s?.ready ? 'ok' : u.ready && !a.engine?.on ? 'miss' : 'opt', 'The engine', a.s?.ready ? `running, version ${a.s.version}` : a.engine?.on ? 'starting: the models are loading'
          : a.engine ? `it ${a.engine.ended}` : 'starts when the packages are installed', u.ready && !a.engine?.on ? `<button data-act="restart"${off}>Start it again</button>` : '')}
        ${row(u.ffmpeg ? 'ok' : 'opt', 'ffmpeg', u.ffmpeg ? 'installed' : 'optional: only needed to swap a face in a video file', u.ffmpeg ? '' : extra('ffmpeg', a.mac ? 'brew' : 'ffmpeg'))}
        ${row(u.obs ? 'ok' : 'opt', 'OBS', `${u.obs ? 'installed' : 'optional'}: it provides the camera called OBS Virtual Camera that Zoom, Meet and Teams can pick.${
          a.mac ? ' One time only: open OBS, click Start Virtual Camera, allow it if macOS asks, click Stop Virtual Camera, quit OBS.' : ''}`, u.obs ? '' : extra('obs', 'obs'))}
      </ul>
      ${a.working ? '<p class="help"><span class="busy"></span>Installing. The large files download without a progress bar, so a line can stand still for several minutes.</p>' : ''}
      <pre id="fixlog"${S.log.length ? '' : ' hidden'}></pre>
    </section>
    <section><h2>If the camera does not start</h2>
      <p>${a.mac ? 'macOS asks once whether faceswapper may use the camera. If you said no, allow it under Privacy & Security, Camera, then quit faceswapper and open it again.' : 'Windows can keep apps from the camera. Under Privacy & security, Camera, switch on all three: Camera access, Let apps access your camera, Let desktop apps access your camera.'}</p>
      <p class="row"><button data-act="camera">Open the camera settings</button></p>
    </section>
    <section><h2>Where faceswapper keeps its things</h2>
      <p class="path">${esc(a.data)}</p>
      <p class="help">Its Python, the models, your settings and, once a code has unlocked this computer, the licence (licence.json), all under your user's name. The Reactor key,
        if you use a cloud model, is in the system keychain, not here. Deleting the folder does not give a new trial: the trial is counted by the licence server for this
        computer, and the same code unlocks it again.</p>
      <p class="row"><button data-act="data">Open the folder</button></p>
    </section>
  </div>`;
}
function aboutSheet() {
  return `<div class="sheet-view">
    <div class="row"><div class="mark big" aria-label="faceswapper">faceswapper<i></i></div></div>
    <p class="lead">Real-time face swap for your webcam: choose a face photo, pick your camera, start.</p>
    <p>This window is a face for the faceswapper program, which does all the work on this computer. Your camera picture and your photos stay on it unless you choose a cloud model
      under More options, Model, which sends your camera video and face photo to Reactor and is paid from your own account there.</p>
    <p><b>Use it responsibly.</b> Only use a face you have permission to use, say clearly that the video is a face swap, and never use it to deceive or impersonate anyone.</p>
    <p class="row"><button class="primary" data-link="readme">How to use it</button><button data-link="issues">Report a problem</button><button class="quiet" data-link="licence">AGPL-3.0 licence</button></p>
    <section id="licence" aria-labelledby="licence-h"><h2 id="licence-h">Licence</h2>
      <p id="licence-state"></p>
      <div id="licence-code">${codeBox('about-code')}</div>
      <p class="row" id="licence-links"><button data-link="buy">Get a code</button><button class="quiet" data-link="help">Help</button></p>
      <p class="help">Every feature can be tried for <span id="licence-total">a few minutes</span> in all; then a code unlocks this computer. The time is counted by
        the licence server for this computer, so reinstalling faceswapper or deleting its folder does not start the trial again. The check sends a scrambled identifier
        of this computer, the version of faceswapper, the name of your system and, when you enter one, the code: no pictures, no file names, no account. Once a code has
        unlocked this computer, faceswapper does not ask again, unless the code has an end date: then it is checked with the licence server at each start.</p>
    </section>
    <h2>Built on</h2>
    <p>faceswapper is a modified copy of Deep-Live-Cam; the swap itself is their work. uv installs Python and the packages, Electron draws this window.</p>
    <p class="row">${[['original', 'Deep-Live-Cam'], ['repo', 'Source on GitHub'], ['uv', 'uv'], ['electron', 'Electron']].map(([k, name]) => `<button class="quiet" data-link="${k}">${name}</button>`).join('')}</p>
    <p class="versions" id="versions"></p>
    <p class="row versions" id="updates">${updateLine()}</p>
  </div>`;
}
function drawSheet() {
  const a = S.a, sheet = $('#sheet');
  sheet.hidden = S.view === 'live';
  document.querySelectorAll('#side [data-view]').forEach((b) => b.classList.toggle('on', b.dataset.view === S.view));
  if (S.view === 'live') { delete S.drawn.sheet; return; }
  // About is built once when it opens, and filled in place: its code box is never rebuilt under the keyboard
  const what = S.view === 'setup' ? ['setup', a.setup, a.engine?.on, a.engine?.ended, a.s?.ready, a.s?.version, a.working, a.data] : ['about'];
  if (fresh('sheet', what)) {
    sheet.innerHTML = closeX('data-view="live"') + (S.view === 'setup' ? setupSheet() : aboutSheet());
    log();
  }
  const versions = $('#versions');
  if (versions) text(versions, `App ${a.app}${a.s?.version ? `, faceswapper ${a.s.version}` : ''}.`);
}

// ---- the trial and the code. The engine decides (modules/licence.py): the page shows state.licence and passes a typed
// code on. A page whose dialog was taken away still swaps nothing, because the engine refuses.
const codeBox = (id) => `<form class="code">
    <label for="${id}">Code</label>
    <input id="${id}" name="code" type="text" maxlength="64" autocomplete="off" spellcheck="false" autocapitalize="off" placeholder="XXXXX-XXXXX-XXXXX-XXXXX">
    <button class="primary" name="unlock">Unlock</button>
  </form>
  <p class="note said" data-note aria-live="polite"></p>`;
$('#lock-code').innerHTML = codeBox('lock-field');
// the field, Unlock and the note of the last check, wherever they are: only what changed is touched. `instead`: a
// sentence of the dialog's own in place of the note (lock: a Try again that got no answer)
function fillCode(where, L, instead = '') {
  const form = $('form.code', where), busy = !!L.busy || !!S.coding;
  form.unlock.disabled = busy;
  text(form.unlock, busy ? 'Checking…' : 'Unlock');
  // the note of the last check, unless it is one from before the dialog last came up by itself (lock) and no code
  // has been checked since (sendCode): that check was of another code, maybe in another box
  text($('[data-note]', where), instead || (L.note && L.note !== S.hush ? L.note : ''));
  if (L.state === 'licensed' && form.code.value) form.code.value = '';
}
// the trial's length in About, never rounded up: 150 s is "2 minutes 30 seconds"
const trialLength = (total) => {
  const t = Math.max(0, Math.floor(Number(total) || 0)), m = Math.floor(t / 60), r = t % 60;
  const n = (k, word) => `${k} ${word}${k === 1 ? '' : 's'}`;
  return t < 120 ? n(t, 'second') : `${n(m, 'minute')}${r ? ` ${n(r, 'second')}` : ''}`;
};
function drawLicence() {
  const L = S.a.s?.licence || null, state = L?.state;
  const must = state === 'over' || state === 'offline';  // nothing can be swapped: the dialog stays until that changes
  // "Unlocked. Thank you." as the dialog goes. S.was is the last state the engine said: a look it did not answer in
  // between changes nothing.
  if (state === 'licensed' && S.was && S.was !== 'licensed' && L.note) toast(L.note);
  if (!L || state === 'licensed') S.lockAsked = false;
  if (L) S.was = state;
  const line = $('#trial');  // the trial line, which is also "Enter a code"
  line.hidden = !L || state === 'licensed';
  if (L) { text($('#trial-text'), L.message); line.title = L.message; }
  // About's part first, then the dialog: a dialog that goes must not hand the keyboard back to a box hidden after it
  const part = $('#licence');
  if (part) {
    text($('#licence-state'), L ? L.message : 'Shown here once faceswapper is running.');
    $('#licence-links').hidden = !L;
    $('#licence-code').hidden = !L || state === 'licensed';
    if (L) {
      fillCode($('#licence-code'), L);
      text($('#licence-total'), trialLength(L.total_s));
    }
  }
  lock(L && (must || S.lockAsked) ? L : null, must);
}
// The dialog: up for L, down for null. Up, the rest of the window is inert and the keyboard is in the field; down, the
// keyboard goes back to where it was, or to the picture when that is no longer to be seen. The X and Escape only
// while it may be closed (opened from the trial line).
function lock(L, must) {
  const box = $('#lock'), up = !!L;
  // Down only because the engine said nothing (no state answer, or no engine)? Any answer of the engine while it is
  // down (the trial, a restarted engine) makes its next opening a new one.
  if (!up) S.lockQuiet = (!box.hidden || S.lockQuiet) && !S.a.s?.licence;
  if (up === box.hidden) {
    if (up) S.lockFrom = document.activeElement;  // before inert takes the keyboard away from it
    if (up && must && !S.lockAsked && !S.lockQuiet) {
      // Up by itself (the trial ran out, the server could not be reached): nothing from an earlier opening, neither
      // the code typed then nor what was said about it. A code being typed in About now comes along. Not when it
      // went down only because the engine did not answer for a while: then it is the same opening, code and all.
      const about = $('#about-code');
      $('#lock-field').value = about && about.getClientRects().length ? about.value : '';
      S.hush = L.note || null;
    }
    for (const sel of ['#side', '#stage', '#more']) $(sel).inert = up;
    box.hidden = !up;
    if (up) {
      $('#lock-field').focus();
    } else {
      S.retry = S.still = null;
      // the field just hidden may still count as focused until the next frame: what took the keyboard is checked by name
      const back = S.lockFrom, seen = (el) => el && el !== document.body && el.isConnected && el.getClientRects().length > 0;
      if (seen(back)) back.focus();
      if (!seen(back) || document.activeElement !== back) $('#stage').focus();
    }
  }
  if (!up) return;
  $('#lock-x').hidden = must;
  text($('#lock-message'), L.message);
  // "Try again": only where asking the server again can help (licence.status()["retry"]: not with no licence server
  // set or no identifier), and while it asks, off and saying so, as Unlock does. "checking" is read only here, while
  // offline: during the trial it is true for a moment at every chunk.
  const retry = $('#lock-retry'), field = $('#lock-field'), offline = L.state === 'offline', checking = offline && !!L.checking;
  retry.hidden = !(offline && L.retry === true);
  retry.disabled = checking;
  text(retry, checking ? 'Checking…' : 'Try again');
  // A Try again that asked and got nothing (offline again) says so, until the state changes, and the keyboard goes
  // back to it if it was there when pressed and is still where the dialog put it meanwhile (the field, untouched).
  const r = S.retry, now = JSON.stringify([L.state, L.message, L.checking, L.busy, L.note, L.retry]);
  if (r && checking) r.asked = true;
  if (r && (!offline || (r.asked && !checking))) {
    S.retry = null;
    if (offline) S.still = now;
    if (offline && r.focus && !retry.hidden && document.activeElement === field && field.value === r.value) retry.focus();
  }
  if (S.still && (S.still !== now || S.coding)) S.still = null;
  fillCode(box, L, S.still ? 'Still no answer from the licence server.' : '');
  // a button that went away or turned off (Try again, Unlock pressed with the mouse) would take the keyboard with it
  const at = document.activeElement;
  if (!box.contains(at) || at.disabled || at.hidden) $('#lock-field').focus();
}
async function sendCode(form) {
  const value = form.code.value.trim();
  if (!value) { form.code.focus(); return toast('Type or paste the code first.'); }
  if (S.coding || S.a.s?.licence?.busy) return;
  S.coding = true;  // off at once, before the engine's "busy" comes back
  drawLicence();
  // The engine took this code (its answer is "busy", the note cleared): what it says next is about this code. Not
  // before: an old note let through for a moment would be read out as the answer to this one.
  if (await call('code', { value })) S.hush = null;
  S.coding = false;
  drawLicence();
}
function log(line) {
  if (line !== undefined) { S.log.push(line); if (S.log.length > 400) S.log.shift(); }
  const pre = $('#fixlog');
  if (!pre || !S.log.length) return;
  pre.hidden = false;
  pre.textContent = S.log.slice(-200).join('\n');
  pre.scrollTop = pre.scrollHeight;
}

// ---- everything that can be clicked
const ACTS = {
  photos: () => call('photos?'),
  target: () => call('target?'),
  save: () => call('save?'),
  start: async () => {
    S.starting = true;
    draw();
    const s = await call('start');
    S.starting = false;
    draw();
    if (s && !s.live && /camera/i.test(s.status)) toast(`${s.status} If no other app is using it, the camera may not be allowed: see Setup.`);
  },
  stop: async () => {  // ending a cloud session takes a few seconds: the button says so meanwhile
    S.stopping = true;
    draw();
    await call('stop');
    S.stopping = false;
    draw();
  },
  reset: () => call('reset'),
  forget: () => call('forget'),
  swap: () => { S.pic++; return call('swap'); },
  random: () => { S.pic++; return call('random'); },  // saved under the same file name each time: a new picture all the same
  more: () => { S.more = !S.more; if (S.more) S.view = 'live'; draw(); (S.more ? $('#more button') : $('#morebtn')).focus(); },
  model: () => {  // "Change" under the three steps: More options, on the card "Model", the keyboard on its first menu
    S.view = 'live';  // a sheet and the options do not fit side by side
    S.more = true;
    draw();
    const menu = $('#more [data-set=cb_cloud]'), card = menu?.closest('details');
    if (!card) return;
    card.open = true;
    $('#more').scrollTop = 0;  // "Model" is the first card: its top, the heading and the X all in view
    menu.focus();
  },
  restart: async () => { await fsw.restart(); S.turn++; refresh(); },
  setup: async () => {
    const waiting = fsw.setup();
    setTimeout(refresh, 300);  // "Installing…" on the button
    const r = await waiting;
    toast(r.ok ? 'Installed. The engine is starting: the first time it downloads the models, about 1 GB.' : `Not installed. ${r.error || ''}`);
    if (r.ok) S.view = 'live';
    refresh();
  },
  camera: () => fsw.open('camera'),
  data: () => fsw.open('data'),
  lock: () => { S.lockAsked = true; drawLicence(); },
  lockClose: () => { S.lockAsked = false; drawLicence(); },
  retry: async () => {
    S.retry = { focus: document.activeElement === $('#lock-retry'), value: $('#lock-field').value };
    const s = await call('retry');
    if (!S.retry) return;
    if (!s) { S.retry = null; return; }  // not asked: the refusal is in a toast
    S.retry.asked = true;  // the answer is in: offline and not checking now means nothing came
    drawLicence();
  },
  update: () => fsw.update('install'),
  checkUpdate: () => fsw.update('check'),
};
async function fix(name) {
  const r = await fsw.fix(name);
  toast(r.ok ? 'Installed.' : `Not installed. ${r.error || ''}`);
  const idle = !S.a.s?.live && !S.a.s?.busy;  // never under a webcam that is on or a file being swapped
  if (r.ok && name === 'ffmpeg' && idle) await fsw.restart();  // so that the engine finds it
  else if (r.ok && name === 'ffmpeg') toast('Installed. faceswapper uses it from its next start.');
  S.turn++;
  refresh();
}

document.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.disabled || (!$('#lock').hidden && !b.closest('#lock'))) return;  // nothing behind the dialog, also from a script
  const d = b.dataset;
  if (d.view) {
    S.view = d.view;
    if (d.view !== 'live') S.more = false;  // a sheet and the options do not fit side by side in a small window
    draw();
    (d.view === 'live' ? $('#stage') : $('#sheet button')).focus();
  }
  else if (d.link) fsw.open(d.link);
  else if (d.fix) fix(d.fix);
  else if (d.act) Promise.resolve(ACTS[d.act]()).catch((err) => toast(words(err)));
});
// a switch or a menu is one click on the engine; a slider is sent while it moves, at most twelve times a second
document.addEventListener('change', (e) => {
  const el = e.target;
  if (!el.dataset?.set) return;
  clearTimeout(S.sliding);
  S.sliding = null;
  call('set', { name: el.dataset.set, value: el.type === 'checkbox' ? el.checked : +el.value });
});
document.addEventListener('input', (e) => {
  const el = e.target;
  if (el.type !== 'range' || !el.dataset.set || S.sliding) return;
  S.sliding = setTimeout(() => { S.sliding = null; call('set', { name: el.dataset.set, value: +el.value }); }, 80);
});
document.addEventListener('submit', (e) => {
  e.preventDefault();
  if (e.target.matches('form.code')) return sendCode(e.target);
  if (e.target.id !== 'key') return;
  const value = e.target.key.value.trim();
  if (!value) return toast('Paste the key into the box first.');
  call('key', { value });  // the box is emptied once Reactor accepted the key
});
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  if (!$('#lock').hidden) {  // the sheet and More options stay as they are under the dialog
    if (!$('#lock-x').hidden) ACTS.lockClose();
    return;
  }
  const sheet = S.view !== 'live';
  if (sheet) S.view = 'live'; else if (S.more) S.more = false; else return;
  draw();
  (sheet ? $('#stage') : $('#morebtn')).focus();
});
// a photo dropped on step 1, or a file dropped on "Choose a photo or video"
const zone = (e) => e.target.closest?.('.photo, .target');
document.addEventListener('dragover', (e) => { e.preventDefault(); zone(e)?.classList.add('over'); });
document.addEventListener('dragleave', (e) => zone(e)?.classList.remove('over'));
document.addEventListener('drop', (e) => {
  e.preventDefault();
  const z = zone(e);
  if (!z || z.disabled || !$('#lock').hidden) return;
  z.classList.remove('over');
  const paths = [...e.dataTransfer.files].map((f) => fsw.pathOf(f)).filter(Boolean);
  if (paths.length) call(z.classList.contains('photo') ? 'photos' : 'target', z.classList.contains('photo') ? { paths } : { path: paths[0] });
});

// the picture did not come (the engine was busy for a moment): asked for again, as long as the webcam is on
$('#live').addEventListener('error', () => setTimeout(() => { if (S.streaming) $('#live').src = `live/stream?${Date.now()}`; }, 500));
$('#live').addEventListener('load', () => { if (S.a && S.streaming && !S.pictured) drawStage(); });  // the first picture: shown at once, not at the next look
fsw.onLog(log);
fsw.onUpdate((u) => { if (S.a) { S.a.update = u; update(u); } });
// asked again half a second after the last answer came: a slow engine is never asked twice at once
const tick = () => refresh().catch(() => {}).finally(() => setTimeout(tick, 500));
tick();
