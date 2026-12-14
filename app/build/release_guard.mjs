// Stops a release build of a copy that could never unlock: run first by `npm run dist`, before anything is built.
//   node build/release_guard.mjs [path to licence.py]      (default: ../modules/licence.py)
// modules/licence.py must name the licence server's public key (KEYS, at least one, 64 hex characters each) and
// a SERVER on https://. Without a key every answer of the server is refused, and every person who installs the
// build is locked out from the first start with "no licence server set".
// FACESWAPPER_DIST_LOCAL=1 (read here only, never by the app or the engine) lets a try-out build through whose
// SERVER is on http://127.0.0.1 (a stand-in on the building computer), still with a key; it says so.
import fs from 'node:fs';
import path from 'node:path';

const file = path.resolve(process.argv[2] || path.join(import.meta.dirname, '..', '..', 'modules', 'licence.py'));
const local = process.env.FACESWAPPER_DIST_LOCAL === '1';
const stop = (why) => {
  console.error(`Release build stopped, nothing was built: ${why}`);
  process.exit(1);
};

let source;
try { source = fs.readFileSync(file, 'utf8'); } catch (e) { stop(`${file} could not be read (${e.code || e.message}).`); }
// Where the one value of NAME starts. Every assignment is counted, `NAME =`, `NAME: "annotation" =` or `NAME +=`,
// at any indentation and after a ";" on a line: a second one in an `if` block or on the same line would change the
// value this reads. There must be exactly one, at the start of a line (the module's top level).
const valueOf = (name) => {
  const all = [...source.matchAll(new RegExp(`(^|;)([ \\t]*)${name}[ \\t]*(?::[^=\\n]*)?((?:[-+*/%@&|^]|//|\\*\\*|<<|>>)?)=(?!=)\\s*`, 'gm'))];
  if (all.length !== 1) stop(`${file} should set ${name} once, at its top level, and sets it ${all.length} times.`);
  const [m] = all;
  if (m[1] || m[2] || m[3]) stop(`${file} sets ${name} inside a block, after a ";" or with an operator, not plainly at its top level.`);
  return m.index + m[0].length;
};

const server = (/^(["'])([^"'\n]*)\1/.exec(source.slice(valueOf('SERVER'))) || [])[2];
if (server === undefined) stop(`SERVER in ${file} is not a plain string.`);

const rest = source.slice(valueOf('KEYS')).replace(/#[^\n]*/g, '');  // comments say nothing (a key has no #)
const open = rest[0], close = { '(': ')', '[': ']' }[open];
const end = close ? rest.indexOf(close) : -1;
if (end < 0) stop(`KEYS in ${file} is not a tuple or a list written out.`);
const inside = rest.slice(1, end);
const keys = [...inside.matchAll(/(["'])([^"'\n]*)\1/g)].map((m) => m[2]);
if (inside.replace(/(["'])([^"'\n]*)\1/g, '').replace(/[\s,]/g, '')) stop(`KEYS in ${file} holds something that is not a string.`);
if (!keys.length) stop(`KEYS in ${file} is empty: no answer of the licence server could be checked, so every copy would be locked from its first start. Put the server's public key in it.`);
const bad = keys.find((k) => !/^[0-9a-fA-F]{64}$/.test(k));
if (bad !== undefined) stop(`KEYS in ${file} holds "${bad.slice(0, 20)}", which is not a key of 64 hex characters.`);

if (/^https:\/\/[^\s/?#@]+(\/|$)/.test(server)) {
  console.log(`Release guard: ${keys.length} licence key${keys.length === 1 ? '' : 's'}, server ${server}. Building.`);
} else if (local && /^http:\/\/127\.0\.0\.1(:\d+)?(\/|$)/.test(server)) {
  console.log(`Release guard: FACESWAPPER_DIST_LOCAL=1, a TRY-OUT build against the server on this computer, ${server}`
    + ` (${keys.length} key${keys.length === 1 ? '' : 's'}). Not for release: no one else can reach that server.`);
} else {
  stop(`SERVER in ${file} is "${server}", which does not start with https://.${local ? ' FACESWAPPER_DIST_LOCAL=1 lets only http://127.0.0.1 through.' : ''}`);
}
