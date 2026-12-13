// Builds the insightface wheel the app installs: `node build/wheel.mjs` (needs uv; run by `npm run dist`).
// insightface is published as source only, and installing that needs a C++ compiler (on Windows: Visual Studio Build
// Tools) for one file this program never uses. This builds the same source with that file left out, into a wheel that
// installs on any computer. modules/__init__.py puts an empty module in the file's place.
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const SOURCE = 'https://files.pythonhosted.org/packages/0b/8d/0f4af90999ca96cf8cb846eb5ae27c5ef5b390f9c090dd19e4fa76364c13/insightface-0.7.3.tar.gz';
const SHA256 = 'f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7';  // as PyPI lists it
const COMPILED = 'ext_modules=cythonize(extensions)';

const out = path.join(import.meta.dirname, '..', 'wheels');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'insightface-'));
const source = Buffer.from(await (await fetch(SOURCE)).arrayBuffer());
if (crypto.createHash('sha256').update(source).digest('hex') !== SHA256) throw new Error('The insightface download is not the file expected.');
fs.writeFileSync(path.join(tmp, 'source.tar.gz'), source);
execFileSync('tar', ['-xzf', 'source.tar.gz', '--strip-components', '1'], { cwd: tmp });
const setup = fs.readFileSync(path.join(tmp, 'setup.py'), 'utf8');
if (!setup.includes(COMPILED)) throw new Error('setup.py is not as expected: the compiled file was not left out.');
fs.writeFileSync(path.join(tmp, 'setup.py'), setup.replace(COMPILED, 'ext_modules=[]'));
const built = path.join(tmp, 'built');
execFileSync('uv', ['build', '--wheel', '--python', '3.12', '--out-dir', built, tmp], { stdio: 'inherit' });
const made = fs.readdirSync(built).filter((f) => f.endsWith('.whl'));
if (made.length !== 1 || !made[0].endsWith('-none-any.whl')) throw new Error(`Expected one wheel for any computer, got: ${made.join(', ')}`);
fs.rmSync(out, { recursive: true, force: true });  // only now: a build that failed leaves the wheel of the last good one
fs.mkdirSync(out);
fs.copyFileSync(path.join(built, made[0]), path.join(out, made[0]));
fs.rmSync(tmp, { recursive: true, force: true });
console.log(`wheels/${made[0]}`);
