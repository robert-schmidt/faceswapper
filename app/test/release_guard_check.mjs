// Checks build/release_guard.mjs without building anything: `node test/release_guard_check.mjs [licence.py]`.
// It runs the guard on the given licence.py (default: this checkout's modules/licence.py) as it is, then on copies of
// it in a temp folder with KEYS and SERVER changed, with and without FACESWAPPER_DIST_LOCAL=1, and checks that
// `npm run dist` runs the guard before anything else. Prints one line per case; exits 1 if any case is wrong.
import { spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const here = import.meta.dirname, guard = path.join(here, '..', 'build', 'release_guard.mjs');
const given = path.resolve(process.argv[2] || path.join(here, '..', '..', 'modules', 'licence.py'));
const original = fs.readFileSync(given, 'utf8');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'release-guard-'));
const key = crypto.randomBytes(32).toString('hex');
let wrong = 0;

// a copy of licence.py with its KEYS and SERVER lines replaced (null: left as they are)
const copy = (name, { keys = null, server = null } = {}) => {
  let s = original;
  if (keys !== null) s = s.replace(/^KEYS\b[^=\n]*=\s*\([^)]*\)/m, `KEYS: "tuple[str, ...]" = ${keys}`);
  if (server !== null) s = s.replace(/^SERVER\s*=\s*"[^"\n]*"/m, `SERVER = "${server}"`);
  const file = path.join(tmp, `${name}.py`);
  fs.writeFileSync(file, s);
  return file;
};
const check = (what, file, { local = false, pass, says }) => {
  const env = { ...process.env };
  delete env.FACESWAPPER_DIST_LOCAL;
  if (local) env.FACESWAPPER_DIST_LOCAL = '1';
  const r = spawnSync(process.execPath, [guard, file], { env, encoding: 'utf8' });
  const out = `${r.stdout}${r.stderr}`.trim();
  const right = (r.status === 0) === pass && says.test(out);
  if (!right) wrong++;
  console.log(`${right ? 'ok  ' : 'WRONG'} ${what}: exit ${r.status}: ${out}`);
};

const emptyNow = /^KEYS[^=\n]*=\s*\(\s*\)/m.test(original);  // today's checkout: no key yet, so a release must be refused
check(`as it is (${given})`, given, emptyNow ? { pass: false, says: /KEYS .* is empty/ } : { pass: true, says: /Building\./ });
check('empty KEYS, https', copy('empty', { keys: '()', server: 'https://chronic.ro/api/licence' }), { pass: false, says: /KEYS .* is empty/ });
check('empty KEYS, http://127.0.0.1, with the override', copy('empty-local', { keys: '()', server: 'http://127.0.0.1:8123/api/licence' }), { local: true, pass: false, says: /KEYS .* is empty/ });
check('a key, http://127.0.0.1', copy('local', { keys: `("${key}",)`, server: 'http://127.0.0.1:8123/api/licence' }), { pass: false, says: /does not start with https:\/\// });
check('a key, http://127.0.0.1, with the override', copy('local', { keys: `("${key}",)`, server: 'http://127.0.0.1:8123/api/licence' }), { local: true, pass: true, says: /FACESWAPPER_DIST_LOCAL=1, a TRY-OUT build/ });
check('a key, http://example.com, with the override', copy('elsewhere', { keys: `("${key}",)`, server: 'http://example.com/api/licence' }), { local: true, pass: false, says: /lets only http:\/\/127\.0\.0\.1 through/ });
check('a key, http://127.0.0.1.evil.test, with the override', copy('evil', { keys: `("${key}",)`, server: 'http://127.0.0.1.evil.test/api' }), { local: true, pass: false, says: /does not start with https:\/\// });
check('a key, https', copy('release', { keys: `("${key}",)`, server: 'https://chronic.ro/api/licence' }), { pass: true, says: /1 licence key, server https:\/\/chronic\.ro\/api\/licence\. Building\./ });
check('two keys over several lines with a comment, https', copy('two', { keys: `(\n    "${key}",  # the first (2026)\n    '${key.toUpperCase()}',\n)`, server: 'https://chronic.ro/api/licence' }), { pass: true, says: /2 licence keys/ });
check('a key too short, https', copy('short', { keys: `("${key.slice(2)}",)`, server: 'https://chronic.ro/api/licence' }), { pass: false, says: /not a key of 64 hex characters/ });
check('KEYS from a function, https', copy('code', { keys: '(tuple(load()))', server: 'https://chronic.ro/api/licence' }), { pass: false, says: /not a string/ });
check('no such file', path.join(tmp, 'none.py'), { pass: false, says: /could not be read/ });
// a copy that would pass (a key, https), with more written into it: a second assignment anywhere is refused
const release = { keys: `("${key}",)`, server: 'https://chronic.ro/api/licence' };
const more = (name, change) => { const file = copy(name, release); fs.writeFileSync(file, change(fs.readFileSync(file, 'utf8'))); return file; };
const afterServer = (add) => (s) => s.replace(/^SERVER\s*=\s*"[^"\n]*"[^\n]*/m, (line) => `${line}\n${add}`);
check('SERVER set again in an indented block', more('indented-server', afterServer('if sys.platform == "win32":\n    SERVER = "http://127.0.0.1:1"')),
  { pass: false, says: /should set SERVER once, at its top level, and sets it 2 times/ });
check('KEYS emptied in an indented block', more('indented-keys', afterServer('if sys.platform == "win32":\n\tKEYS = ()')),
  { pass: false, says: /should set KEYS once, at its top level, and sets it 2 times/ });
check('SERVER set again after ";" on its line', more('semicolon-server', (s) => s.replace(/^(SERVER\s*=\s*"[^"\n]*")/m, '$1; SERVER = "http://127.0.0.1:1"')),
  { pass: false, says: /should set SERVER once, at its top level, and sets it 2 times/ });
check('KEYS set again after ";" on another line', more('semicolon-keys', afterServer('import sys; KEYS = ()')),
  { pass: false, says: /should set KEYS once, at its top level, and sets it 2 times/ });
check('SERVER added to with +=', more('augmented', afterServer('SERVER += "/../elsewhere"')),
  { pass: false, says: /should set SERVER once, at its top level, and sets it 2 times/ });
check('SERVER set once, only in an indented block', more('only-indented', (s) => s.replace(/^(SERVER\s*=)/m, 'if True:\n    $1')),
  { pass: false, says: /sets SERVER inside a block, after a ";" or with an operator, not plainly at its top level/ });
check('SERVER set once, only after ";"', more('only-semicolon', (s) => s.replace(/^(SERVER\s*=)/m, 'import os; $1')),
  { pass: false, says: /sets SERVER inside a block, after a ";" or with an operator, not plainly at its top level/ });
check('SERVER and KEYS only read elsewhere (==, an indented use, longer names)', more('reads', afterServer(
  'SERVER_NOTE = "x"\nKEYS_HELP: str = "y"\nif SERVER == "z":\n    print(SERVER, KEYS)\n    SERVER != KEYS\n# SERVER = "http://127.0.0.1:1"')),
  { pass: true, says: /1 licence key, server https:\/\/chronic\.ro\/api\/licence\. Building\./ });

const dist = JSON.parse(fs.readFileSync(path.join(here, '..', 'package.json'), 'utf8')).scripts.dist;
const first = /^node build\/release_guard\.mjs && /.test(dist);
if (!first) wrong++;
console.log(`${first ? 'ok  ' : 'WRONG'} npm run dist runs the guard before anything else: ${dist}`);

fs.rmSync(tmp, { recursive: true, force: true });
console.log(wrong ? `release guard check: ${wrong} WRONG` : 'release guard check: all right');
process.exit(wrong ? 1 : 0);
