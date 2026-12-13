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
  const option = (name) => js(`return S.a.s.options.find((o) => o.name === ${JSON.stringify(name)}).value`);
  const change = (sel, how) => js(`const el = document.querySelector(${JSON.stringify(sel)}); ${how}; el.dispatchEvent(new Event('change', { bubbles: true }))`);
  const ok = (cond, what) => { if (!cond) throw new Error(what); console.log('e2e ✓', what); };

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
      console.log('e2e ok');
      return app.quit();
    }
    ok(await js(`return document.querySelectorAll('#steps .step').length === 3 && document.querySelector('#more').hidden`), 'a webcam user sees three steps and nothing else to choose');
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
    await shot('7-about');
    await click('#sheet .close');
    await until('the picture again', `document.querySelector('#sheet').hidden && S.view === 'live'`);
    ok(true, 'the X at the top of About goes back to the picture');
    console.log('e2e ok');
    app.quit();  // as a person quits: the engine is asked to stop first
  } catch (e) {
    console.log('e2e FAILED:', e.message);
    console.log('e2e the engine last said:\ne2e   ' + (the.engine()?.lines.slice(scenario === 'smoke' ? -80 : -8).join('\ne2e   ') || 'nothing'));
    await shot('failed').catch(() => {});
    app.exit(1);
  }
};
