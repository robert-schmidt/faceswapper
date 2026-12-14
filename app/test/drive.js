// Drives the real window from inside the app (development only: main.js loads this when FACESWAPPER_APP_DRIVE names it).
const fs = require('node:fs');
const path = require('node:path');

module.exports = async (win, app, asked, the) => {
  const shots = process.env.FACESWAPPER_APP_SHOTS, scenario = process.env.FACESWAPPER_APP_SCENARIO;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const js = (code) => win.webContents.executeJavaScript(`(async () => { ${code} })()`);
  const until = async (what, cond, ms = 20000) => {
    for (const t = Date.now(); ;) {
      const r = await js(`return (${cond})`);
      if (r) return r;
      if (Date.now() - t > ms) throw new Error(`timed out waiting for ${what}`);
      await sleep(200);
    }
  };
  const picture = async () => (await win.webContents.capturePage()).toPNG();
  const shot = async (name) => { await sleep(400); fs.writeFileSync(path.join(shots, `${name}.png`), await picture()); };
  const click = (sel) => js(`document.querySelector(${JSON.stringify(sel)}).click()`);
  const text = (sel) => js(`return document.querySelector(${JSON.stringify(sel)})?.textContent || ''`);
  const flat = async (sel) => (await text(sel)).replace(/\s+/g, ' ');  // as read: the lines of the page's source are not the lines on screen
  const option = (name) => js(`return S.a.s.options.find((o) => o.name === ${JSON.stringify(name)}).value`);
  const change = (sel, how) => js(`const el = document.querySelector(${JSON.stringify(sel)}); ${how}; el.dispatchEvent(new Event('change', { bubbles: true }))`);
  const ok = (cond, what) => { if (!cond) throw new Error(what); console.log('e2e ✓', what); };
  // the keyboard and the mouse as a person uses them (not a script's click(), which an inert page still lets through)
  const key = (keyCode) => {
    win.webContents.focus();
    win.webContents.sendInputEvent({ type: 'keyDown', keyCode });
    if (keyCode === 'Enter') win.webContents.sendInputEvent({ type: 'char', keyCode: '\r' });
    win.webContents.sendInputEvent({ type: 'keyUp', keyCode });
  };
  const type = (words) => { win.webContents.focus(); return win.webContents.insertText(words); };
  const mouse = async (sel) => {
    const [x, y] = await js(`const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return [Math.round(r.x + r.width / 2), Math.round(r.y + r.height / 2)]`);
    for (const t of ['mouseDown', 'mouseUp']) win.webContents.sendInputEvent({ type: t, x, y, button: 'left', clickCount: 1 });
  };
  // a link the app would open in the browser is noted instead: no browser is opened and no site is visited by this test
  const opened = [];
  require('electron').shell.openExternal = async (url) => { opened.push(url); };

  try {
    if (scenario === 'fresh') {
      await until('the setup sheet', `document.querySelector('#sheet [data-act=setup]')`);
      ok(/one-time setup/.test(await text('#idle')) && /installs them by itself/.test(await text('#sheet')), 'with nothing set up the app opens on Setup and says it installs what it needs itself');
      ok(await js(`return document.querySelector('[data-act=start]').disabled && document.querySelector('#morebtn').disabled`), 'and nothing can be started yet');
      await shot('f1-nothing-installed');
      asked.refuse = true;
      await click('[data-act=setup]');
      await until('the question', `!document.querySelector('#toast').hidden`);
      const q = asked.at(-1);
      ok(/download uv [\d.]+ .*checksum/.test(q.detail) && /uv venv --python 3\.12 --managed-python/.test(q.detail)
        && /uv pip install --python .*--only-binary :all: .*-r .*requirements\.txt -r .*requirements-cloud\.txt/.test(q.detail) && /MB to download/.test(q.detail),
        `installing is asked first, with every step and the size: ${q.detail.split('\n')[2].slice(0, 70)}`);
      ok(/you said no/.test(await text('#toast')), 'answered no, nothing is installed');
      console.log('e2e ok');
      return app.exit(0);
    }

    if (scenario === 'install' || scenario === 'smoke') {  // a computer with nothing set up: the Setup button installs everything, then the engine starts by itself
      await until('the setup sheet', `document.querySelector('#sheet [data-act=setup]')`);
      const began = Date.now();
      await click('[data-act=setup]');
      await until('the installing', `S.a.working && /Installing/.test(document.querySelector('#sheet').textContent)`);
      await until('the first lines', `S.log.length > 3 || !S.a.working`, 120000);
      await shot('i1-installing');
      await until('the install', `!S.a.working`, 1500000);
      if (!(await js(`return S.a.setup.ready`))) console.log('e2e the install said:\ne2e   ' + (await js(`return S.log.slice(-25).join('\\ne2e   ')`)));
      ok(await js(`return S.a.setup.ready`), `the Setup button installed Python and the packages in ${Math.round((Date.now() - began) / 1000)} s: ${await text('#toast')}`);
      ok(/[\\/]env[\\/]/.test(the.engine()?.child.spawnfile || ''), 'and the engine started by itself, on the Python the app installed');
    }
    await until('the first screen', `document.querySelector('#idle h1') && S.view === 'live'`);
    // one look at the page: the heading, the sentence under it and what the engine was doing when they were drawn
    const [head, said, fetching] = await js(`const i = document.querySelector('#idle'); return [i.querySelector('h1').textContent, i.querySelector('p').textContent, !!S.a.engine?.fetching]`);
    ok(/Getting ready/.test(head), 'while the models load the window says so');
    ok(fetching ? /Downloading models/.test(said) : /Nothing is being downloaded/.test(said), `and whether a model is being downloaded (${fetching}): "${said}"`);
    if (scenario === 'early') {  // quit while the models load, once the first of them has its copy in the temp folder
      const pid = the.engine().child.pid, os = require('node:os');
      for (const t = Date.now(); !fs.readdirSync(os.tmpdir()).some((f) => f.startsWith('onnxruntime-') && f.includes(`-${pid}-`)); await sleep(100)) {
        if (Date.now() - t > 120000) throw new Error('no model was loaded');
      }
      console.log(`e2e engine pid ${pid}, quit while loading`);
      return app.quit();
    }
    await shot('1-loading');
    const began = Date.now();
    await until('the engine', `S.phase === 'ready' || S.phase === 'stopped'`, scenario === 'smoke' ? 900000 : 180000);  // a first start downloads the models, about 1 GB
    if (await js(`return S.phase`) !== 'ready') throw new Error(`the engine stopped: ${the.engine()?.ended}`);
    console.log(`e2e engine pid ${the.engine().child.pid}, ready after ${Math.round((Date.now() - began) / 1000)} s`);
    if (scenario === 'smoke') {  // a clean machine and the real program, no clip: what it installed runs, and says on what
      const hardware = await js(`return S.a.s.hardware`);
      ok(/Face swap model: \S+ on \S+/.test(hardware) && (await js(`return S.a.s.version`)), `the engine the app installed is running. ${hardware}`);
      ok(await js(`return document.querySelectorAll('#steps .step').length === 3 && !!document.querySelector('#camera')`), 'and the window shows the three steps');
      ok(await js(`return S.a.s.licence.state === 'trial'`), `and the trial, from the test's licence server: ${await js(`return S.a.s.licence.message`)}`);
      console.log('e2e ok');
      return app.quit();
    }
    if (scenario === 'again') return await again();
    if (scenario === 'trial') return await trial();
    if (scenario === 'down') return await down();
    ok(await js(`return document.querySelectorAll('#steps .step').length === 3 && document.querySelector('#more').hidden`), 'a webcam user sees three steps and nothing else to choose');
    ok(await js(`const b = document.querySelector('#trial'); return !b.hidden && b.tagName === 'BUTTON' && /^Trial: \\d+:\\d\\d left\\.Enter a code$/.test(b.textContent)`),
      `during the trial a line under the steps says how much is left, and is the button to enter a code: ${await text('#trial')}`);
    ok(await js(`const L = S.a.s.licence; return L.state === 'trial' && L.retry === true && typeof L.checking === 'boolean' && document.querySelector('#lock').hidden`),
      'the engine\'s licence state carries "retry" and "checking"; during the trial no dialog');
    ok((await text('#camera')).includes('Test camera') && /Choose a face photo to begin/.test(await text('#idle h1')), 'the camera is listed and the first thing asked for is a face photo');
    ok(/Automatic \(inswapper_128\), on this computer/.test(await text('#steps .model')), `under the steps, the model in use: ${await text('#steps .model')}`);

    asked.files = [process.env.FACESWAPPER_APP_FACE];
    await click('[data-act=photos]');
    await until('the face photo', `document.querySelector('.photo img')?.naturalWidth > 0`);
    ok(/^Ready/.test(await text('#idle h1')), 'the chosen face photo is shown, and the app is ready');
    await shot('2-photo-chosen');

    await click('[data-act=start]');
    await until('the live picture', `!document.querySelector('#live').hidden && document.querySelector('#live').naturalWidth >= 640`, 60000);
    console.log('e2e live');
    if (scenario === 'crash') return;  // the test kills the app now, webcam on
    for (const t = Date.now(); !the.engine().lines.some((l) => l.startsWith('TEST a swapped face')); await sleep(200)) {
      if (Date.now() - t > 30000) throw new Error('a picture is shown, but the swap model never drew a face into one');
    }
    ok(true, 'the face in it is swapped: the swap model drew into the picture (engine_with_clip.py reports it)');
    ok(/The webcam is on\. Click Stop to end it\./.test(await text('#status')), `the webcam is on, and the window says how to stop: ${await text('#status')}`);
    const first = await picture();
    await sleep(700);
    ok(!first.equals(await picture()), 'the picture is live: it changes');
    ok((await js(`return document.querySelector('#live').naturalWidth`)) === 1280, 'at the size the camera gives (1280 wide), not a small copy');
    await shot('3-live');
    // as after a long stall (the engine gives up on a reader that stands still): the stream is gone, the page was not told
    await js(`document.querySelector('#live').src = 'live/photo/source?cut-off'`);
    await until('the engine to have no reader', `S.a.s.live && !S.a.s.watched`, 10000);
    await until('the picture to be asked for again', `/live\\/stream/.test(document.querySelector('#live').src) && S.a.s.watched && document.querySelector('#live').naturalWidth === 1280`, 10000);
    const back = await picture();
    await sleep(700);
    ok(!back.equals(await picture()), 'a live picture that was cut off is asked for again by itself, and moves again');
    if (scenario === 'install') {
      await click('[data-act=stop]');
      await until('the stop', `document.querySelector('#live').hidden`);
      console.log('e2e ok');
      return app.quit();
    }

    // More options by its own button first, and its Model card closed: "Change" has to open that card again
    await click('#morebtn');
    await until('more options', `!document.querySelector('#more').hidden && document.querySelectorAll('#more details').length >= 4`);
    ok(await js(`const card = document.querySelector('#more details'); return card.dataset.card === 'Model' && card.open && !!card.querySelector('[data-set=cb_cloud]') && !!card.querySelector('[data-set=cb_swap_model]')`),
      'More options starts on its first card, Model, with where the swap is made and the face model');
    await js(`document.querySelector('#more details').open = false`);
    await click('#morebtn');
    await until('more options to close', `document.querySelector('#more').hidden`);
    await click('[data-act=model]');
    await until('more options', `!document.querySelector('#more').hidden`);
    ok(await js(`const more = document.querySelector('#more'), card = more.querySelector('details');
      return card.dataset.card === 'Model' && card.open && more.scrollTop === 0 && document.activeElement.dataset.set === 'cb_cloud'`),
      'Change, under the model, opens More options at the Model card, opened again, with the keyboard on where the swap is made');
    ok(/Mirror the picture/.test(await text('#more')) && /Flips the picture left to right/.test(await text('#more')), 'More options lists the options with the line under each saying what it does');
    ok(!/A different face for each person/.test(await text('#more')), 'without the option that needs a window of its own');
    await js(`document.activeElement.blur()`);
    await shot('4-more-options');  // before anything is changed: the README shows the recommended settings
    await change('[data-set=sw_mirror]', 'el.checked = true');
    await until('the mirror', `S.a.s.options.find((o) => o.name === 'sw_mirror').value === true`);
    await change('[data-set=s_sharpness]', 'el.value = 20');
    await until('the slider', `S.a.s.options.find((o) => o.name === 's_sharpness').value === 20`);
    ok(await js(`return S.a.s.changed`), 'a switch and a slider changed in the window reach the engine while the webcam is on');

    await click('[data-act=stop]');
    await until('the stop', `document.querySelector('#live').hidden && /^Ready/.test(document.querySelector('#idle h1').textContent)`);
    ok(true, 'Stop ends the webcam');

    await change('[data-set=cb_cloud]', 'el.value = "1"');
    await until('the price on the button', `/about \\$0\\.10 a minute/.test(document.querySelector('[data-act=start]').textContent)`);
    ok(/Cost: about \$0\.10 a minute/.test(await text('#cloud-info')) && /until you click Stop/.test(await text('#cloud-info')) && !/preview window/.test(await text('#more')),
      'a cloud model says what it does, costs and cannot do, in words that fit this window');
    ok(!(await js(`return document.querySelector('#cloud-key').hidden`)) && /\$1\.02 at most/.test(await text('#cloud-limit')), 'with the box for the key and the most one start can cost');
    ok(/in the cloud, about \$0\.10 a minute/.test(await text('#steps .model')) && await js(`return document.querySelector('[data-field=cb_swap_model]').hidden
      && document.querySelector('[data-set=sw_show_fps]').disabled && !document.querySelector('[data-set=sw_mirror]').disabled
      && /cloud model/.test(document.querySelector('[data-set=sw_mirror]').closest('details').querySelector('[data-note]').textContent)`),
      'the model line names the cloud model; the face model is gone, what the cloud model does not use is switched off, and the card says so');
    await shot('5-cloud-model');
    asked.refuse = true;
    const before = asked.length;
    await click('[data-act=start]');
    await until('the question', `!document.querySelector('[data-act=start]')?.disabled`);
    const q = asked.at(-1);
    ok(asked.length === before + 1 && /about \$0\.10 a minute\?/.test(q.message) && /\$1\.02 at most/.test(q.detail) && q.button === 'Start and pay', `a paid start says its price first: ${q.message}`);
    ok(!(await js(`return S.a.s.live`)), 'and answered no, nothing starts');
    asked.refuse = false;

    await click('[data-act=reset]');
    await until('the reset', `S.a.s.options.find((o) => o.name === 'cb_cloud').value === 0 && !S.a.s.changed`);
    ok(!(await option('sw_mirror')) && !/\$/.test(await text('[data-act=start]')), 'Back to recommended settings: this computer again, free, every option as shipped');
    await until('the face model to come back', `!document.querySelector('[data-field=cb_swap_model]').hidden`);
    ok(await js(`return !document.querySelector('[data-set=sw_show_fps]').disabled && [...document.querySelectorAll('#more [data-note]')].every((note) => note.hidden)`),
      'and with it the face model is back, Show speed can be switched again, and no card carries a note');
    await click('#more .close');
    await until('more options to close', `document.querySelector('#more').hidden`);
    ok(true, 'the X at the top of More options closes it');

    await click('[data-view=setup]');
    await until('setup', `document.querySelector('#sheet .needs')`);
    ok(/running, version/.test(await text('#sheet')), 'Setup shows what is installed and that the engine runs');
    await shot('6-setup');
    await click('[data-view=about]');
    await until('about', `/Use it responsibly/.test(document.querySelector('#sheet').textContent)`);
    ok(/^Trial: \d+:\d\d left\.$/.test(await text('#licence-state')) && (await js(`return !!document.querySelector('#licence #about-code') && !document.querySelector('#licence-code').hidden`))
      && /scrambled identifier of this computer/.test(await flat('#licence')), 'About has a part Licence: the trial left, the code box and what the check sends');
    await shot('7-about');
    await click('#sheet .close');
    await until('the picture again', `document.querySelector('#sheet').hidden && S.view === 'live'`);
    ok(true, 'the X at the top of About goes back to the picture');
    console.log('e2e ok');
    app.quit();  // as a person quits: the engine is asked to stop first
  } catch (e) {
    fails(e);
  }

  // a trial of a few seconds (licence_stand_in.mjs): the dialog opened by hand, About's part, the trial running out during
  // Live, a wrong code and the right one
  async function trial() {
    const up = `!document.querySelector('#lock').hidden`, field = `document.querySelector('#lock-field')`, unlock = `document.querySelector('#lock form').unlock`;
    await until('the trial line', `!document.querySelector('#trial').hidden && /^Trial: 0:\\d\\d left\\.$/.test(document.querySelector('#trial-text').textContent)`);
    ok(true, `the trial line says what is left of a short trial: ${await text('#trial-text')}`);
    await shot('t1-trial-line');

    // opened by the person during the trial: it can be closed, and what is typed in it stays while the page redraws
    await js(`document.querySelector('#trial').focus()`);
    await key('Enter');
    await until('the dialog', up);
    ok(await js(`const box = document.querySelector('#lock [role=dialog]'); return box.getAttribute('aria-modal') === 'true'
      && document.getElementById(box.getAttribute('aria-labelledby')).textContent === 'Unlock faceswapper'
      && document.activeElement === ${field} && ${field}.type === 'text' && ${field}.labels[0].textContent === 'Code' && ${field}.autocomplete === 'off' && !${field}.spellcheck
      && ['#side', '#stage', '#more'].every((s) => document.querySelector(s).inert) && !document.querySelector('#lock-x').hidden && document.querySelector('#lock-retry').hidden`),
      'the trial line opens the dialog: modal, labelled by its heading, the keyboard in a plain labelled code field, the window behind it inert; with an X, no Try again');
    await type('abc12');
    await sleep(1600);  // three redraws
    ok(await js(`return document.activeElement === ${field} && ${field}.value === 'abc12' && ${field}.selectionStart === 5`), 'three redraws later the typed text, the caret and the keyboard are where they were');
    await shot('t2-dialog-trial');
    await key('Escape');
    await until('the dialog to close', `document.querySelector('#lock').hidden`);
    ok(await js(`return document.activeElement.id === 'trial' && !document.querySelector('#side').inert && document.querySelector('#sheet').hidden`), 'Escape closes it during the trial, the keyboard is back on the trial line, nothing else changed');

    // About: the trial, the code box, the two links, what the check sends; typing there survives the redraws too
    await click('[data-view=about]');
    await until('about', `document.querySelector('#licence #about-code') && /^Trial:/.test(document.querySelector('#licence-state').textContent)`);
    ok(/a scrambled identifier of this computer, the version of faceswapper, the name of your system and, when you enter one, the code: no pictures, no file names/.test(await flat('#licence'))
      && /deleting its folder does not start the trial again/.test(await flat('#licence')), 'About\'s part Licence says what the check sends, and that deleting the folder gives no new trial');
    await js(`document.querySelector('#about-code').focus()`);
    await type('xyz');
    await sleep(1600);
    ok(await js(`const f = document.querySelector('#about-code'); return document.activeElement === f && f.value === 'xyz' && f.selectionStart === 3`), 'and its code box keeps what is typed while the page redraws');
    await click('#licence [data-link=buy]');
    await click('#licence [data-link=help]');
    await js(`await fsw.open('https://example.com/'); await fsw.open('javascript:alert(1)')`);
    await sleep(800);
    ok(opened.sort().join(' ') === 'https://chronic.ro/apps?app=faceswapper https://github.com/robert-schmidt/faceswapper', `Get a code and Help open the engine's two addresses and nothing else: ${opened.join(' ')}`);
    await shot('t3-about-trial');
    await js(`document.querySelector('#about-code').value = ''`);
    await click('#sheet .close');
    await until('the picture again', `document.querySelector('#sheet').hidden`);

    // the trial runs out during Live
    asked.files = [process.env.FACESWAPPER_APP_FACE];
    await click('[data-act=photos]');
    await until('the face photo', `document.querySelector('.photo img')?.naturalWidth > 0`);
    await click('[data-act=start]');
    await until('the live picture', `!document.querySelector('#live').hidden && document.querySelector('#live').naturalWidth >= 640`, 60000);
    ok(true, 'the webcam is on during the trial');
    await shot('t4-live-trial');
    await until('the trial to run out', `${up} && S.a.s.licence.state === 'over'`, 90000);
    await until('the picture to stop', `document.querySelector('#live').hidden && !S.a.s.live`, 15000);
    ok(await js(`return document.querySelector('#lock-x').hidden && document.activeElement === ${field} && document.querySelector('#lock-message').textContent === S.a.s.licence.message
      && document.querySelector('#trial-text').textContent === S.a.s.licence.message && document.querySelector('#lock-retry').hidden`), `the trial ran out during Live: the picture stopped and the dialog came up, without an X or Try again: ${await text('#lock-message')}`);
    ok(await js(`return ${field}.value === ''`), 'up by itself, the dialog does not show the code typed into it at an earlier opening');
    await key('Escape');
    await mouse('#morebtn');
    await sleep(800);
    ok(await js(`return ${up} && document.querySelector('#more').hidden && S.view === 'live' && document.activeElement === ${field}`),
      'Escape and a click on More options behind it do nothing: the dialog stays and nothing opens under it');
    // the engine decides, not the page: a start sent past the dialog, as from the developer tools, swaps nothing
    const lines = the.engine().lines.length;
    await js(`await fsw.call('start').catch(() => null)`);
    await sleep(3000);
    ok(await js(`return !S.a.s.live && document.querySelector('#live').hidden`), `a start sent past the dialog (as from the developer tools) is refused by the engine: ${the.engine().lines.slice(lines).join(' / ') || await text('#status')}`);
    await js(`call('code', { value: 'x'.repeat(65) })`);  // a click the engine refuses: its toast is in front of the dialog
    await until('the toast', `!document.querySelector('#toast').hidden`);
    ok(await js(`const t = getComputedStyle(document.querySelector('#toast')), l = getComputedStyle(document.querySelector('#lock'));
      return +t.zIndex > +l.zIndex && t.position === 'fixed'`), `a refused click's toast shows in front of the dialog: ${await text('#toast')}`);
    await shot('t5-over');

    // a wrong code, by the keyboard
    await type('WRONG-00000-00000-00000');
    await key('Enter');
    await until('the check', `${unlock}.disabled && ${unlock}.textContent === 'Checking…'`, 5000);
    ok(true, 'Enter sends the code: Unlock is off and says Checking… while the engine asks');
    await until('the answer', `/not known/.test(document.querySelector('#lock [data-note]').textContent)`, 15000);
    ok(await js(`return ${up} && document.querySelector('#lock [data-note]').getAttribute('aria-live') === 'polite' && !${unlock}.disabled && ${field}.value === 'WRONG-00000-00000-00000'`),
      `a wrong code: the dialog says so in a live region, keeps what was typed and stays: ${await text('#lock [data-note]')}`);
    await shot('t6-wrong-code');
    // the right one, by the Unlock button
    await js(`${field}.select()`);
    await type(process.env.FACESWAPPER_APP_CODE);
    await click('#lock form [name=unlock]');
    await until('the licence', `S.a.s.licence.state === 'licensed' && document.querySelector('#lock').hidden`, 15000);
    ok(await js(`return document.querySelector('#trial').hidden && !document.querySelector('#side').inert && document.activeElement !== document.body`),
      `the right code: unlocked at once, the dialog gone, the trial line gone, the keyboard back in the window: ${await text('#toast')}`);
    await shot('t7-unlocked');
    await click('[data-act=start]');
    await until('the live picture', `!document.querySelector('#live').hidden && document.querySelector('#live').naturalWidth >= 640`, 60000);
    ok(true, 'and the webcam starts again, without a restart');
    await click('[data-act=stop]');
    await until('the stop', `document.querySelector('#live').hidden`);
    await click('[data-view=about]');
    await until('about', `document.querySelector('#licence-state')?.textContent === 'Unlocked on this computer.'`);
    ok(await js(`return document.querySelector('#licence-code').hidden`), 'About says it is unlocked on this computer, with no code box');
    await shot('t8-about-unlocked');
    console.log('e2e ok');
    app.quit();
  }

  // a licence server that says what is left but grants no seconds (licence_stand_in.mjs, /down, each answer after
  // 1.5 s): the first start waits for the first seconds and swaps nothing, Try again shows that it asks, and a file
  // save stops without saying that the trial ended
  async function down() {
    const up = `!document.querySelector('#lock').hidden`, field = `document.querySelector('#lock-field')`, retry = `document.querySelector('#lock-retry')`;
    await until('the trial line', `/^Trial: 60:00 left\\.$/.test(document.querySelector('#trial-text').textContent)`);
    asked.files = [process.env.FACESWAPPER_APP_FACE];
    await click('[data-act=photos]');
    await until('the face photo', `document.querySelector('.photo img')?.naturalWidth > 0`);
    await click('[data-act=start]');
    await until('the wait for the first seconds', `S.a.s.live && S.a.s.licence.checking && /Checking the licence/.test(document.querySelector('#idle h1').textContent)
      && document.querySelector('#live').hidden && !document.querySelector('#idle').hidden`, 15000);
    ok(true, `the first start of a run waits in the engine for the trial's first seconds: the webcam is on, no picture yet, and the stage says why: ${await flat('#idle')}`);
    await shot('d1-waiting-for-the-first-seconds');
    await until('the dialog', `${up} && S.a.s.licence.state === 'offline' && !S.a.s.live`, 20000);
    ok(await js(`const L = S.a.s.licence; return !S.pictured && document.querySelector('#live').hidden && L.retry === true
      && /could not reach its licence server/.test(document.querySelector('#lock-message').textContent) && document.querySelector('#lock-x').hidden
      && !${retry}.hidden && ${retry}.textContent === 'Try again' && !${retry}.disabled && document.activeElement === ${field} && ${field}.value === ''`),
      `no seconds came: no picture was ever shown, and the dialog came up by itself with the reason and Try again: ${await text('#lock-message')}`);
    await shot('d2-offline');
    await mouse('#lock-retry');
    await until('Try again to ask', `${retry}.disabled && ${retry}.textContent === 'Checking…' && S.a.s.licence.state === 'offline' && S.a.s.licence.checking`, 5000);
    ok(await js(`return ${up} && document.querySelector('#lock').contains(document.activeElement)`), 'Try again is off and says Checking… while the engine asks again; the keyboard stays in the dialog');
    await shot('d3-try-again-checking');
    await until('the dialog to go by itself', `document.querySelector('#lock').hidden && S.a.s.licence.state === 'trial'`, 15000);
    ok(await js(`return !document.querySelector('#side').inert && document.activeElement !== document.body`), 'the server answered: the trial is back and the dialog went by itself');
    // a photo saved while the server still grants nothing
    await click('#morebtn');
    await until('more options', `!document.querySelector('#more').hidden && document.querySelector('#target')`);
    asked.files = [process.env.FACESWAPPER_APP_FACE];
    await click('[data-act=target]');
    await until('the file to swap', `S.a.s.target && !document.querySelector('#save').disabled`);
    asked.save = path.join(process.env.FACESWAPPER_APP_DATA, 'swapped.png');
    await click('#save');
    await until('the job to stop', `/^The job stopped\\. Nothing was saved\\./.test(S.a.s.status)`, 60000);
    const status = await js(`return S.a.s.status`);
    ok(!fs.existsSync(asked.save) && /could not reach its licence server/.test(status) && !/trial ended/.test(status),
      `a file save the server granted no seconds for stops, saves nothing and says so, not that the trial ended: ${status}`);
    await until('the dialog again', `${up} && S.a.s.licence.state === 'offline'`, 10000);
    await shot('d4-save-stopped');
    console.log('e2e ok');
    app.quit();
  }

  // started again after the code: the licence file alone unlocks it
  async function again() {
    ok(await js(`return S.a.s.licence.state === 'licensed' && document.querySelector('#trial').hidden && document.querySelector('#lock').hidden`), 'started again, still unlocked: no trial line, no dialog');
    await click('[data-view=about]');
    await until('about', `document.querySelector('#licence-state')?.textContent === 'Unlocked on this computer.'`);
    ok(true, 'About says: Unlocked on this computer.');
    console.log('e2e ok');
    app.quit();
  }

  async function fails(e) {
    console.log('e2e FAILED:', e.message);
    console.log('e2e the engine last said:\ne2e   ' + (the.engine()?.lines.slice(scenario === 'smoke' ? -80 : -8).join('\ne2e   ') || 'nothing'));
    await shot('failed').catch(() => {});
    app.exit(1);
  }
};
