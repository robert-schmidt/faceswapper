// A stand-in for the licence server (chronic.ro's /api/licence) for the app's tests: the same wire format as the
// real one (modules/licence.py), a key pair made fresh for each run, on 127.0.0.1 only. e2e.mjs starts it.
//   node licence_stand_in.mjs <seconds of the short trial>
// It prints one line, {"url", "key", "code"}, then one line per request it answered, and ends when its input closes
// (so also when the test that started it dies). Three trials, by the first part of the path: <url>/long (an hour,
// for every scenario that is not about the trial), <url>/short (the seconds given), each counted per computer, and
// <url>/down: a server that answers every request after 1.5 s, says truthfully what is left (want_s 0) but fails
// every request for seconds (HTTP 502), so nothing can ever be swapped and nothing is counted.
import crypto from 'node:crypto';
import http from 'node:http';

const CHUNK = 10, TRIALS = { long: 3600, short: Math.max(1, Math.floor(Number(process.argv[2]) || 15)), down: 3600 };
const DOWN_MS = 1500;  // long enough for the window to show that it is asking ("Checking the licence…", "Checking…")
const { publicKey, privateKey } = crypto.generateKeyPairSync('ed25519');
const key = Buffer.from(publicKey.export({ format: 'jwk' }).x, 'base64url').toString('hex');
// a code as the real server makes them: 20 characters of Crockford base32, in four groups
const ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
const code = [...crypto.randomBytes(20)].map((b) => ALPHABET[b % 32]).join('').match(/.{5}/g).join('-');
const normal = (c) => c.toUpperCase().replace(/[\s-]/g, '').replace(/O/g, '0').replace(/[IL]/g, '1');
const used = new Map();  // "<trial> <device>" -> seconds granted

const sign = (fields) => {
  const payload = JSON.stringify(fields);
  return JSON.stringify({ payload, sig: crypto.sign(null, Buffer.from(payload), privateKey).toString('base64') });
};
const server = http.createServer((req, res) => {
  const route = /^\/(long|short|down)\/v1\/(trial|activate)$/.exec(req.url);
  if (req.method !== 'POST' || !route) return res.writeHead(404).end('not found');
  let body = '';
  req.setEncoding('utf8');
  req.on('data', (part) => { body += part; if (body.length > 2048) req.destroy(); });
  req.on('end', () => {
    let q = null;
    try { q = JSON.parse(body); } catch { /* answered below */ }
    if (!q || q.v !== 1 || q.product !== 'faceswapper' || !/^[0-9a-f]{64}$/.test(q.device) || !/^[0-9a-f]{32}$/.test(q.nonce)) return res.writeHead(400).end('bad request');
    const [, trial, what] = route, total = TRIALS[trial], id = `${trial} ${q.device}`;
    if (trial === 'down' && !(what === 'trial' && q.want_s === 0)) {  // a request for seconds (or a code) fails
      console.log(JSON.stringify({ trial, what, answer: 'failed', want: q.want_s }));
      return setTimeout(() => res.writeHead(502).end('bad gateway'), DOWN_MS);
    }
    const base = { v: 1, product: q.product, device: q.device, nonce: q.nonce, at: Math.floor(Date.now() / 1000) };
    let answer;
    if (what === 'trial' && Number.isInteger(q.want_s) && q.want_s >= 0 && q.want_s <= CHUNK) {
      const before = used.get(id) || 0, grant = Math.min(q.want_s, CHUNK, total - before);
      used.set(id, before + grant);
      answer = { ...base, kind: 'trial', grant_s: grant, left_s: total - before - grant, total_s: total };
    } else if (what === 'activate' && typeof q.code === 'string' && q.code.length <= 64) {
      answer = normal(q.code) === normal(code) ? { ...base, kind: 'licence', licence: 1, until: null } : { ...base, kind: 'refused', reason: 'unknown_code' };
    } else answer = { ...base, kind: 'refused', reason: 'bad_request' };
    console.log(JSON.stringify({ trial, what, answer: answer.kind, want: q.want_s, grant: answer.grant_s, left: answer.left_s }));
    // a code takes a moment, as over the internet: the window's "Checking…" can be seen
    setTimeout(() => res.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' }).end(sign(answer)), trial === 'down' ? DOWN_MS : what === 'activate' ? 1000 : 0);
  });
});
server.listen(0, '127.0.0.1', () => console.log(JSON.stringify({ url: `http://127.0.0.1:${server.address().port}`, key, code })));
process.stdin.on('end', () => process.exit(0)).resume();
