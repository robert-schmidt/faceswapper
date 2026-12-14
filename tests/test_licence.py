"""The trial and the licence (modules.licence): the signature check, the computer's identifier and the state
machine, against a stand-in for the server that signs with a key made here.

Nothing here goes on line except to a server of its own on 127.0.0.1, and nothing touches the real licence file:
every test sets licence.FILE, SERVER, KEYS, the HTTP call, the clock and the identifier first, and puts the
module back to "just imported" (licence._reset) before and after.
"""
import base64
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import Mock, mock_open, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from modules import licence  # noqa: E402

# Ed25519 signing, the reference code of RFC 8032 section 6, written apart from the module so that the module's
# check is not tested against itself.
P = 2 ** 255 - 19
Q = 2 ** 252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
GX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
GY = 46316835694926478169428394003475163141307993866256225615783033603165251855960
G = (GX, GY, 1, GX * GY % P)


def _add(a, b):
    p, q = (a[1] - a[0]) * (b[1] - b[0]) % P, (a[1] + a[0]) * (b[1] + b[0]) % P
    r, s = 2 * a[3] * b[3] * D % P, 2 * a[2] * b[2] % P
    e, f, g, h = q - p, s - r, s + r, q + p
    return e * f, g * h, f * g, e * h


def _mul(n, point):
    total = (0, 1, 1, 0)
    while n:
        if n & 1:
            total = _add(total, point)
        point, n = _add(point, point), n >> 1
    return total


def _compress(point):
    z = pow(point[2], P - 2, P)
    x, y = point[0] * z % P, point[1] * z % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _expand(secret):
    h = hashlib.sha512(secret).digest()
    a = int.from_bytes(h[:32], "little")
    return (a & ((1 << 254) - 8)) | (1 << 254), h[32:]


def public_key(secret: bytes) -> bytes:
    return _compress(_mul(_expand(secret)[0], G))


def sign(secret: bytes, message: bytes) -> bytes:
    a, prefix = _expand(secret)
    key = _compress(_mul(a, G))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % Q
    big_r = _compress(_mul(r, G))
    k = int.from_bytes(hashlib.sha512(big_r + key + message).digest(), "little") % Q
    return big_r + ((r + k * a) % Q).to_bytes(32, "little")


# RFC 8032 section 7.1: secret key, public key, message, signature (TEST 1, 2, 3 and SHA(abc); TEST 1024 is
# left out for its length).
VECTORS = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
    ("833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
     "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
     "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
     "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704"),
]
DEV = hashlib.sha256(b"faceswapper/1|TEST-COMPUTER").hexdigest()
OTHER = hashlib.sha256(b"faceswapper/1|ANOTHER-COMPUTER").hexdigest()
GOOD = "GOOD0-CODE0-12345-ABCDE"


def _flip(data: bytes, bit: int) -> bytes:
    out = bytearray(data)
    out[bit // 8] ^= 1 << (bit % 8)
    return bytes(out)


def _no_root_y() -> int:
    """A y for which no x exists, found with the curve's equation alone."""
    y = 2
    while pow((y * y - 1) * pow(D * y * y + 1, P - 2, P) % P, (P - 1) // 2, P) != P - 1:
        y += 1
    return y


class Ed25519Test(unittest.TestCase):
    def test_rfc_8032_vectors(self):
        for secret, key, message, signature in VECTORS:
            secret, key, message, signature = map(bytes.fromhex, (secret, key, message, signature))
            self.assertEqual(public_key(secret), key)   # the test's own signing is right
            self.assertEqual(sign(secret, message), signature)
            self.assertTrue(licence._verify(key, message, signature))

    def test_one_flipped_bit_anywhere_fails(self):
        _, key, message, signature = map(bytes.fromhex, VECTORS[2])
        for bit in range(512):
            self.assertFalse(licence._verify(key, message, _flip(signature, bit)), f"signature bit {bit}")
        for bit in range(256):
            self.assertFalse(licence._verify(_flip(key, bit), message, signature), f"key bit {bit}")
        for bit in range(16):
            self.assertFalse(licence._verify(key, _flip(message, bit), signature), f"message bit {bit}")

    def test_another_key_fails(self):
        _, key, message, signature = map(bytes.fromhex, VECTORS[2])
        self.assertFalse(licence._verify(bytes.fromhex(VECTORS[1][1]), message, signature))

    def test_s_not_below_the_group_order_fails(self):
        # S + Q passes the group equation ([Q]B is the neutral point), so only the range check stops it.
        for _, key, message, signature in VECTORS:
            key, message, signature = map(bytes.fromhex, (key, message, signature))
            s = int.from_bytes(signature[32:], "little")
            self.assertFalse(licence._verify(key, message, signature[:32] + (s + Q).to_bytes(32, "little")))

    def test_wrong_lengths_fail(self):
        _, key, message, signature = map(bytes.fromhex, VECTORS[2])
        for k, s in ((key[:31], signature), (key + b"\0", signature), (key, signature[:63]),
                     (key, signature + b"\0"), (b"", b"")):
            self.assertFalse(licence._verify(k, message, s))

    def test_points_that_do_not_decode_fail(self):
        _, key, message, signature = map(bytes.fromhex, VECTORS[2])
        no_root = _no_root_y().to_bytes(32, "little")
        y_too_big = P.to_bytes(32, "little")                    # y = p: not canonical
        negative_zero = (1 | (1 << 255)).to_bytes(32, "little")  # x = 0 with its sign bit set
        for bad in (no_root, y_too_big, negative_zero):
            self.assertIsNone(licence._point(bad))
            self.assertFalse(licence._verify(bad, message, signature))
            self.assertFalse(licence._verify(key, message, bad + signature[32:]))

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_signatures_made_by_node(self):
        script = r"""
const c = require('crypto');
const { publicKey, privateKey } = c.generateKeyPairSync('ed25519');
const messages = ['', 'hello', '{"v":1,"kind":"trial","note":"é…"}', c.randomBytes(1000).toString('hex')];
console.log(JSON.stringify({
  key: publicKey.export({ format: 'der', type: 'spki' }).subarray(12).toString('hex'),
  signed: messages.map(m => [Buffer.from(m).toString('hex'), c.sign(null, Buffer.from(m), privateKey).toString('hex')]),
}));
"""
        out = subprocess.run(["node", "-e", script], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             timeout=30, check=True).stdout
        made = json.loads(out)
        key = bytes.fromhex(made["key"])
        for message, signature in made["signed"]:
            message, signature = bytes.fromhex(message), bytes.fromhex(signature)
            self.assertTrue(licence._verify(key, message, signature))
            self.assertFalse(licence._verify(key, message + b"x", signature))
            self.assertFalse(licence._verify(key, message, _flip(signature, 300)))


def _smbios(*structures: bytes) -> bytes:
    table = b"".join(structures)
    return bytes([0, 3, 4, 0]) + len(table).to_bytes(4, "little") + table


def _structure(kind: int, formatted: bytes, *strings: bytes) -> bytes:
    head = bytes([kind, 4 + len(formatted)]) + b"\x10\x00" + formatted
    return head + (b"".join(s + b"\0" for s in strings) + b"\0" if strings else b"\0\0")


class IdentifierTest(unittest.TestCase):
    UUID = uuid.UUID("4C4C4544-0042-3510-8048-B4C04F4E3732")

    def setUp(self):
        licence._reset()
        self.addCleanup(licence._reset)

    def system(self, value: uuid.UUID) -> bytes:
        # type 1: manufacturer, product, version, serial (string numbers), then the UUID, then wake-up type
        return _structure(1, bytes([1, 2, 0, 3]) + value.bytes_le + b"\x06", b"Maker", b"Model", b"Serial")

    def test_smbios_table(self):
        table = _smbios(_structure(0, bytes(14), b"Vendor", b"1.0"), _structure(2, bytes(4)),
                        self.system(self.UUID), _structure(127, b""))
        self.assertEqual(licence._smbios_uuid(table), "4C4C4544-0042-3510-8048-B4C04F4E3732")

    def test_fillers_and_missing_uuids_read_as_nothing(self):
        for filler in ("00000000-0000-0000-0000-000000000000", "FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF",
                       "03000200-0400-0500-0006-000700080009"):
            self.assertEqual(licence._smbios_uuid(_smbios(self.system(uuid.UUID(filler)))), "")
        self.assertEqual(licence._smbios_uuid(_smbios(_structure(0, bytes(14), b"Vendor"), _structure(127, b""))),
                         "")
        self.assertEqual(licence._smbios_uuid(_smbios(_structure(127, b""), self.system(self.UUID))), "")

    def test_damaged_tables_read_as_nothing(self):
        whole = _smbios(_structure(0, bytes(14), b"Vendor"), self.system(self.UUID))
        for cut in range(len(whole)):
            self.assertIn(licence._smbios_uuid(whole[:cut]), ("", "4C4C4544-0042-3510-8048-B4C04F4E3732"))
        self.assertEqual(licence._smbios_uuid(whole[:-22]), "")   # the type 1 structure is cut in its UUID
        self.assertEqual(licence._smbios_uuid(_smbios(bytes([1, 2, 0, 0]))), "")   # a length under 4
        for n in range(300):
            licence._smbios_uuid(os.urandom(n))   # never raises

    def test_mac_asks_ioreg_with_nothing_on_its_input(self):
        out = '  "IOPlatformSerialNumber" = "X"\n  "IOPlatformUUID" = "0A1B2C3D-0000-1111-2222-333344445555"\n'
        run = Mock(return_value=Mock(stdout=out))
        with patch.object(licence.sys, "platform", "darwin"), patch.object(licence.subprocess, "run", run):
            self.assertEqual(licence.device(),
                             hashlib.sha256(b"faceswapper/1|0A1B2C3D-0000-1111-2222-333344445555").hexdigest())
            licence.device()
        run.assert_called_once()   # read once per run
        self.assertEqual(run.call_args.args[0], ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"])
        self.assertIs(run.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(run.call_args.kwargs["timeout"], 5)

    def test_linux_reads_machine_id(self):
        with patch.object(licence.sys, "platform", "linux"), \
                patch("modules.licence.open", mock_open(read_data="0123456789abcdef0123456789abcdef\n"), create=True):
            self.assertEqual(licence.device(),
                             hashlib.sha256(b"faceswapper/1|0123456789abcdef0123456789abcdef").hexdigest())

    def test_nothing_throws_out_of_device(self):
        for trouble in (OSError("no"), subprocess.TimeoutExpired("ioreg", 5), UnicodeDecodeError("x", b"", 0, 1, "")):
            licence._reset()
            with patch.object(licence, "_raw", side_effect=trouble):
                self.assertEqual(licence.device(), "")
        for nothing in ("", "   ", "00000000-0000-0000-0000-000000000000"):
            licence._reset()
            with patch.object(licence, "_raw", return_value=nothing):
                self.assertEqual(licence.device(), "")

    def test_a_failed_read_is_tried_again_and_a_good_one_kept(self):
        raw = Mock(side_effect=[OSError("busy"), "", "0A1B2C3D-0000-1111-2222-333344445555", "OTHER"])
        with patch.object(licence, "_raw", raw):
            self.assertEqual(licence.device(), "")
            self.assertEqual(licence.device(), "")
            good = licence.device()
            self.assertEqual(good, hashlib.sha256(b"faceswapper/1|0A1B2C3D-0000-1111-2222-333344445555").hexdigest())
            self.assertEqual(licence.device(), good)
        self.assertEqual(raw.call_count, 3)

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_this_mac(self):
        first = licence.device()
        licence._reset()
        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertEqual(licence.device(), first)


class Server:
    """Stands in for the licence API: counts this computer's trial seconds and signs every answer like the real
    one, with a key made for each test. `shape` may change a payload before it is signed."""

    def __init__(self, total=300):
        self.secret = os.urandom(32)
        self.key = public_key(self.secret).hex()
        self.total, self.used = total, 0
        self.calls, self.fail, self.shape, self.reason, self.until, self.raw = [], False, None, None, None, None
        self.signer = None   # another secret key to sign with
        self.at = None       # the server's time to sign, when not its clock's
        self.hold = None     # an Event: trial requests wait for it (a slow or held link)
        self.fail_next = 0   # how many of the next requests fail

    def __call__(self, url, body):
        asked = json.loads(body)
        self.calls.append((url, asked))
        if self.hold is not None and url.endswith("/v1/trial"):
            self.hold.wait(30)
        if self.fail or self.fail_next:
            self.fail_next = max(self.fail_next - 1, 0)
            raise OSError("unreachable")
        if self.raw is not None:
            return self.raw
        base = {"v": 1, "product": asked["product"], "device": asked["device"], "nonce": asked["nonce"],
                "at": int(time.time()) if self.at is None else self.at}
        if url.endswith("/v1/trial"):
            grant = min(asked["want_s"], licence.CHUNK_S, self.total - self.used)
            self.used += grant
            payload = {**base, "kind": "trial", "grant_s": grant, "left_s": self.total - self.used,
                       "total_s": self.total}
        elif self.reason:
            payload = {**base, "kind": "refused", "reason": self.reason}
        elif asked["code"].upper().replace(" ", "").replace("-", "") == GOOD.replace("-", ""):
            payload = {**base, "kind": "licence", "licence": 7, "until": self.until}
        else:
            payload = {**base, "kind": "refused", "reason": "unknown_code"}
        if self.shape:
            payload = self.shape(payload)
        return self.answer(payload, self.signer)

    def answer(self, payload, secret=None) -> bytes:
        text = json.dumps(payload)
        signature = sign(secret or self.secret, text.encode())
        return json.dumps({"payload": text, "sig": base64.b64encode(signature).decode()}).encode()

    def trials(self):
        return [asked for url, asked in self.calls if url.endswith("/v1/trial")]


class Base(unittest.TestCase):
    total = 300

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="licence-test-")
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.server = Server(self.total)
        self.now = [1000.0]
        self.device = DEV
        for name, value in (("FILE", os.path.join(self.folder, "faceswapper", "licence.json")),
                            ("SERVER", "https://licence.test/api/licence"), ("KEYS", (self.server.key,)),
                            ("_http", self.server), ("_clock", lambda: self.now[0]),
                            ("device", lambda: self.device)):
            self.enterContext(patch.object(licence, name, value))
        self.enterContext(patch.object(licence._State, "licensed", False))   # tests/licensed.py may be loaded
        licence._reset()
        self.addCleanup(licence._reset)
        self.addCleanup(self.settle)

    def settle(self):
        """Waits for the trial request on its way, if any."""
        with licence._lock:
            self.assertTrue(licence._done.wait_for(lambda: not licence._s.fetching, timeout=10))

    def run_for(self, seconds, step=0.1, slack=0.0):
        """Calls spend() every `step` seconds of the stand-in clock, the answers arriving in between; how many
        calls said yes."""
        yes = 0
        for _ in range(round(seconds / step)):
            self.now[0] += step
            yes += licence.spend(slack)
            self.settle()
        return yes


class TrialTest(Base):
    def test_importing_does_nothing(self):
        script = r"""
import json, sys, threading
sys.path.insert(0, sys.argv[1])
import modules, modules.metadata, modules.model_downloader  # the package and what licence imports
import base64, hashlib, os, re, secrets, subprocess, tempfile, time, urllib.request, uuid
seen = []
def hook(event, args):
    if event == "open" and not str(args[0]).endswith((".py", ".pyc")) or event in (
            "subprocess.Popen", "socket.connect", "socket.getaddrinfo", "_thread.start_new_thread", "os.system"):
        seen.append([event, str(args[0]) if args else ""])
sys.addaudithook(hook)
threads = threading.active_count()
import modules.licence
print(json.dumps([seen, threading.active_count() - threads]))
"""
        out = subprocess.run([sys.executable, "-c", script, ROOT], stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, timeout=60, cwd=self.folder, check=True).stdout
        self.assertEqual(json.loads(out.strip().splitlines()[-1]), [[], 0])

    def test_the_trial_counts_down(self):
        licence.start(wait=5)
        self.assertEqual(self.server.trials()[0]["want_s"], 0)   # at start it only asks what is left
        self.assertEqual(licence.status()["state"], "trial")
        self.assertEqual(licence.status()["left_s"], 300)
        self.assertEqual(self.run_for(30), 300)   # every call said yes
        self.assertIn(licence.status()["left_s"], (269, 270))   # 30 seconds less (and a hair, by floating point)
        # Every yes was on granted seconds: the first call asked for its chunk and waited for it (no time before
        # it to charge), so 299 intervals of 0.1 s were charged against what the server counted.
        self.assertEqual(self.server.trials()[1]["want_s"], licence.CHUNK_S)
        self.assertAlmostEqual(self.server.used - licence._s.granted, 29.9, places=6)
        asked = self.server.trials()[0]
        self.assertEqual(sorted(asked), ["device", "nonce", "os", "product", "v", "version", "want_s"])
        self.assertRegex(asked["nonce"], r"^[0-9a-f]{32}$")
        self.assertEqual((asked["v"], asked["product"], asked["device"]), (1, "faceswapper", DEV))

    def test_a_trial_of_0_seconds_is_over_not_offline(self):
        self.server.total = 0   # the owner may set that for an app
        licence.start(wait=5)
        self.assertEqual((licence.status()["state"], licence.status()["message"]), ("over", licence.OVER))

    def test_status_says_it_in_one_sentence(self):
        self.server.total = 272
        self.assertEqual(licence.status()["message"], "Checking the licence…")
        licence.start(wait=5)
        self.assertEqual(licence.status(), {"state": "trial", "left_s": 272, "total_s": 272,
                                            "message": "Trial: 4:32 left.", "busy": False, "note": "",
                                            "retry": True, "checking": False,
                                            "buy": "https://chronic.ro/apps?app=faceswapper",
                                            "help": "https://github.com/robert-schmidt/faceswapper"})

    def test_idle_time_is_free(self):
        licence.start(wait=5)
        licence.spend()
        self.settle()
        self.assertEqual(licence.status()["left_s"], 300)
        self.now[0] += 1000
        self.assertTrue(licence.spend())
        self.assertEqual(licence.status()["left_s"], 298)   # the pause cost GAP_S, not 1000 s
        self.now[0] += 0.5
        licence.spend()
        self.assertEqual(licence._s.granted, 7.5)

    def test_the_next_chunk_is_asked_in_time(self):
        licence.start(wait=5)
        self.assertEqual(self.run_for(60, step=0.05), 1200)   # never a no
        asked = self.server.trials()[1:]
        self.assertTrue(all(a["want_s"] == licence.CHUNK_S for a in asked))
        self.assertLessEqual(len(asked), 7)   # only when under half a chunk was left
        self.assertEqual(len({a["nonce"] for a in self.server.trials()}), len(self.server.trials()))

    def test_spend_starts_the_first_request_itself(self):
        self.assertTrue(licence.locked())
        self.assertTrue(licence.spend())   # asked for its first chunk and waited for it
        self.assertEqual([a["want_s"] for a in self.server.trials()], [licence.CHUNK_S])
        self.assertEqual(licence.status()["state"], "trial")
        self.assertEqual(licence._s.granted, licence.CHUNK_S)

    def test_with_no_server_nothing_runs(self):
        self.server.fail = True
        licence.start(wait=5)
        for _ in range(50):
            self.now[0] += 0.1
            self.assertFalse(licence.spend())
            self.assertFalse(licence.spend(licence.SLACK_S))
        self.assertTrue(licence.locked())
        self.assertEqual(licence.status()["state"], "offline")
        self.assertEqual(licence.status()["message"], licence.OFFLINE)
        self.assertIsNone(licence.status()["left_s"])

    def test_the_trial_ends(self):
        self.server.total = 25
        licence.start(wait=5)
        yes = self.run_for(40)
        self.assertEqual(self.server.used, 25)
        self.assertTrue(250 <= yes <= 252, yes)   # 25 s at 0.1 s, the first call free
        self.assertEqual(licence.status()["state"], "over")
        self.assertEqual(licence.status()["message"],
                         "The trial time is used up. Enter a code to keep using faceswapper.")
        self.assertEqual(licence.status()["left_s"], 0)
        self.assertTrue(licence.locked())
        asked = len(self.server.calls)
        slack = self.run_for(10, slack=licence.SLACK_S)   # the swap runs over by SLACK_S at most
        self.assertTrue(15 <= slack <= 21, slack)
        self.assertEqual(self.run_for(10), 0)
        self.assertEqual(len(self.server.calls), asked)   # nothing more is asked once nothing is left
        self.assertEqual(self.server.used, 25)

    def test_a_failed_request_is_not_the_end_of_the_trial(self):
        licence.start(wait=5)
        self.run_for(3)
        self.server.fail = True
        self.run_for(20)
        state = licence.status()
        self.assertEqual(state["state"], "offline")
        self.assertEqual(state["message"], licence.OFFLINE)
        self.assertEqual(state["left_s"], 290)   # what the server still holds
        self.assertTrue(licence.locked())
        self.assertFalse(licence.spend())
        self.server.fail = False
        licence.retry()
        self.settle()
        self.assertEqual(licence.status()["state"], "trial")
        self.assertTrue(licence.spend())

    def test_a_failed_request_is_not_repeated_sooner_than_5_s(self):
        self.server.fail = True
        licence.start(wait=5)
        for _ in range(40):
            self.now[0] += 0.1
            licence.spend()
            self.settle()
        self.assertEqual(len(self.server.calls), 1)
        self.now[0] += 1.1
        licence.spend()
        self.settle()
        self.assertEqual(len(self.server.calls), 2)
        licence.retry()   # the button does not wait
        self.settle()
        self.assertEqual(len(self.server.calls), 3)

    def test_no_server_set(self):
        for server, keys in (("", (self.server.key,)), ("https://licence.test/api/licence", ())):
            licence._reset()
            with patch.object(licence, "SERVER", server), patch.object(licence, "KEYS", keys):
                licence.start(wait=5)
                self.assertEqual(licence.status()["message"], "This copy of faceswapper has no licence server set. "
                                 "Update faceswapper, or ask for help on its GitHub page.")
                self.assertFalse(licence.status()["retry"])   # Try again cannot help: the server is in the build
                self.assertEqual(licence.activate(GOOD), (False, licence.NO_SERVER))
        self.assertEqual(self.server.calls, [])

    def test_no_identifier(self):
        self.device = ""
        licence.start(wait=5)
        self.assertEqual(licence.status()["state"], "offline")
        self.assertEqual(licence.status()["message"],
                         "faceswapper could not read this computer's identifier, so it cannot be unlocked here. "
                         "Quit and open it again; if that does not help, ask for help on its GitHub page.")
        self.assertFalse(licence.status()["retry"])
        self.assertEqual(licence.activate(GOOD), (False, licence.NO_DEVICE))
        self.assertEqual(self.server.calls, [])

    def test_an_identifier_read_later_reads_the_licence_file_then(self):
        FileTest.keep(self)
        self.device = ""   # the first read failed
        licence.start(wait=5)
        self.assertEqual(licence.status()["message"], licence.NO_DEVICE)
        self.device = DEV
        licence.retry()
        self.settle()
        self.assertEqual(licence.status()["state"], "licensed")   # the file was read once the identifier was known
        self.assertEqual(self.server.calls, [])

    def test_offline_offers_try_again_and_says_while_it_checks(self):
        self.server.fail = True
        licence.start(wait=5)
        self.assertEqual((licence.status()["state"], licence.status()["retry"]), ("offline", True))
        self.assertNotIn("enter a code", licence.status()["message"])   # a code needs the same server
        self.server.fail, self.server.hold = False, threading.Event()
        licence.retry()
        self.assertTrue(licence.status()["checking"])
        self.server.hold.set()
        self.settle()
        self.assertEqual((licence.status()["state"], licence.status()["checking"]), ("trial", False))

    def test_only_https_or_http_to_this_computer(self):
        for server, asked in (("http://licence.test/api/licence", False), ("ftp://licence.test", False),
                              ("http://127.0.0.1.evil.test/api", False), ("http://127.0.0.1@evil.test/api", False),
                              ("http://127.0.0.1:8123/api/licence", True)):
            licence._reset()
            self.server.calls.clear()
            with patch.object(licence, "SERVER", server):
                licence.start(wait=5)
                self.assertEqual(bool(self.server.calls), asked, server)

    def test_a_replayed_answer_is_refused(self):
        licence.start(wait=5)
        licence.spend()
        self.settle()
        self.server.raw = self.server.answer({"v": 1, "kind": "trial", "product": "faceswapper", "device": DEV,
                                              "nonce": self.server.trials()[0]["nonce"], "at": 0, "grant_s": 10,
                                              "left_s": 280, "total_s": 300})
        self.now[0] += 1
        self.run_for(10)
        self.assertEqual(licence.status()["state"], "offline")
        self.assertLessEqual(licence._s.granted, 0)

    def test_answers_that_must_not_be_believed(self):
        shapes = {
            "another computer": lambda p: {**p, "device": OTHER},
            "another product": lambda p: {**p, "product": "otherapp"},
            "version 2": lambda p: {**p, "v": 2},
            "v as true": lambda p: {**p, "v": True},
            "a licence for a trial question": lambda p: {**p, "kind": "licence", "licence": 1, "until": None},
            "more than was asked": lambda p: {**p, "grant_s": 11},
            "seconds as text": lambda p: {**p, "grant_s": "10"},
            "seconds as true": lambda p: {**p, "grant_s": True},
            "less than nothing left": lambda p: {**p, "left_s": -1},
            "no nonce": lambda p: {k: v for k, v in p.items() if k != "nonce"},
            "another key": lambda p: p,
        }
        for name, shape in shapes.items():
            licence._reset()
            self.server.shape, self.server.raw = shape, None
            self.server.signer = os.urandom(32) if name == "another key" else None
            licence.start(wait=5)
            licence.spend()
            self.settle()
            self.assertEqual((licence.status()["state"], licence.status()["left_s"]), ("offline", None), name)
            self.assertFalse(licence.spend(licence.SLACK_S), name)
        good = json.loads(self.server.answer({"v": 1}))
        for name, raw in (("payload changed after signing", json.dumps({**good, "payload": '{"v": 1} '})),
                          ("signature not base64", json.dumps({**good, "sig": "!!" + good["sig"][2:]})),
                          ("signature too short", json.dumps({**good, "sig": base64.b64encode(b"x" * 63).decode()})),
                          ("not JSON", "<html>"), ("a list", "[]"), ("payload not text", '{"payload": {}, "sig": ""}')):
            licence._reset()
            self.server.shape, self.server.raw, self.server.signer = None, raw.encode(), None
            licence.start(wait=5)
            self.assertEqual(licence.status()["state"], "offline", name)

    def test_a_trial_refusal_shows_its_reason(self):
        self.server.shape = lambda p: {k: v for k, v in p.items() if k not in ("grant_s", "left_s", "total_s")} | \
            {"kind": "refused", "reason": "too_many_new_computers"}
        licence.start(wait=5)
        self.assertEqual(licence.status()["state"], "offline")
        self.assertEqual(licence.status()["message"], licence.REFUSED["too_many_new_computers"])
        self.assertTrue(licence.locked())

    def test_over_passes_through_except_exception(self):
        def a_file_job_loop():
            try:
                raise licence.Over()
            except Exception:
                return "carried on"

        with self.assertRaises(licence.Over):
            a_file_job_loop()

    def test_licensed_paid_takes_no_lock_either(self):
        licence._s.licensed = True
        answer = []
        with licence._lock:
            t = threading.Thread(target=lambda: answer.append(licence.paid()))
            t.start()
            t.join(5)
        self.assertEqual(answer, [True])

    def test_spend_never_raises(self):
        with patch.object(licence, "_clock", side_effect=RuntimeError("clock")):
            self.assertFalse(licence.spend())
        self.assertFalse(licence.spend(float("nan")))

    def test_many_threads_count_the_time_once(self):
        licence.start(wait=5)
        licence.spend()
        self.settle()   # a chunk of 10 s in hand
        ticks, guard = [0], threading.Lock()

        def clock():
            with guard:
                ticks[0] += 1
                return 2000 + ticks[0] / 1000

        answers = []
        with patch.object(licence, "_clock", clock):
            licence.spend()   # the clock jumps to 2000 here (a pause: GAP_S)

            def work():
                answers.extend(licence.spend() for _ in range(300))

            threads = [threading.Thread(target=work) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(answers, [True] * 2400)
        self.assertAlmostEqual(10 - licence.GAP_S - licence._s.granted, 2.4, places=6)   # 2400 ticks of 1 ms
        self.assertEqual(len(self.server.trials()), 2)

    def test_licensed_spend_takes_no_lock(self):
        licence._s.licensed = True
        answer = []
        with licence._lock:
            t = threading.Thread(target=lambda: answer.append(licence.spend()))
            t.start()
            t.join(5)
        self.assertEqual(answer, [True])


class FirstGrantTest(Base):
    """No yes on seconds the server has not granted in this run."""

    def in_thread(self, call):
        done = []
        t = threading.Thread(target=lambda: done.append(call()), daemon=True)
        t.start()
        return t, done

    def test_no_yes_until_the_first_chunk_is_granted(self):
        licence.start(wait=5)   # the start-up answer: 300 s left, nothing granted
        self.server.hold = threading.Event()
        t, done = self.in_thread(licence.spend)
        t.join(0.5)
        self.assertEqual(done, [])   # it waits for the chunk on its way, not say yes meanwhile
        self.server.hold.set()
        t.join(5)
        self.assertEqual(done, [True])
        self.assertEqual(self.server.used, licence.CHUNK_S)

    def test_a_chunk_that_fails_or_is_dropped_swaps_nothing(self):
        licence.start(wait=5)
        self.server.fail = True   # the network goes off after the start-up answer (or a proxy drops the chunk)
        for _ in range(20):
            self.now[0] += 0.1
            self.assertFalse(licence.spend())
            self.assertFalse(licence.spend(licence.SLACK_S))
            self.assertFalse(licence.paid())
        self.assertEqual(self.server.used, 0)

    def test_a_held_chunk_swaps_nothing_and_the_wait_ends(self):
        licence.start(wait=5)
        self.server.hold = threading.Event()
        self.addCleanup(self.server.hold.set)
        with patch.object(licence, "TIMEOUT_S", 0.3):
            began = time.monotonic()
            self.assertFalse(licence.spend())
            waited = time.monotonic() - began
        self.assertTrue(1.0 < waited < 3.0, waited)   # TIMEOUT_S plus a second
        self.assertEqual(licence.status()["state"], "trial")   # what the server said; nothing was granted
        self.assertEqual(licence._s.granted, 0)

    def test_a_slow_first_chunk_does_not_end_the_first_live(self):
        licence.start(wait=5)
        self.server.hold = threading.Event()
        threading.Timer(2.5, self.server.hold.set).start()   # the server answers in 2.5 s
        yes = 0
        for _ in range(50):   # frames at 10 a second, on the licence's clock, no pause for the answer
            self.now[0] += 0.1
            yes += licence.spend()
        self.assertEqual(yes, 50)

    def test_the_first_yes_of_a_run_with_no_start_waits_too(self):
        self.server.hold = threading.Event()
        threading.Timer(0.5, self.server.hold.set).start()
        self.assertTrue(licence.spend())   # the command line's first frame: asked, waited, granted
        self.assertEqual([a["want_s"] for a in self.server.trials()], [licence.CHUNK_S])

    def test_no_wait_when_nothing_can_decide(self):
        for setup in ("offline", "over"):
            licence._reset()
            self.server.fail, self.server.total, self.server.used = setup == "offline", 300, 300 * (setup == "over")
            licence.start(wait=5)
            began = time.monotonic()
            self.assertFalse(licence.spend(), setup)
            self.assertLess(time.monotonic() - began, 0.5, setup)
            self.settle()

    def test_once_seconds_were_granted_spend_never_waits(self):
        licence.start(wait=5)
        self.assertTrue(licence.spend())
        self.server.hold = threading.Event()   # every later chunk is held
        self.addCleanup(self.server.hold.set)
        began = time.monotonic()
        answers = []
        for _ in range(160):
            self.now[0] += 0.1
            answers.append(licence.spend(licence.SLACK_S))
        self.assertLess(time.monotonic() - began, 1.0)   # no call waited
        # 10 s granted, then SLACK_S and GAP_S past them while the next chunk is on its way, then no
        self.assertEqual(answers[:139], [True] * 139)
        self.assertEqual(answers[142:], [False] * 18)

    def test_wait_false_asks_but_does_not_wait(self):
        licence.start(wait=5)
        self.server.hold = threading.Event()
        began = time.monotonic()
        self.assertFalse(licence.spend(wait=False))
        self.assertLess(time.monotonic() - began, 0.5)
        self.assertTrue(licence.status()["checking"])
        self.server.hold.set()
        self.settle()
        self.assertTrue(licence.spend(wait=False))

    def test_many_threads_wait_for_one_request(self):
        licence.start(wait=5)
        self.server.hold = threading.Event()
        waiting = [self.in_thread(licence.spend) for _ in range(16)]
        time.sleep(0.3)
        self.server.hold.set()
        for t, done in waiting:
            t.join(5)
            self.assertEqual(done, [True])
        self.assertEqual([a["want_s"] for a in self.server.trials()], [0, licence.CHUNK_S])   # one chunk asked


class EndOfWorkTest(Base):
    """licence.paid(), the check at the end of a file job: counted as spend(SLACK_S), so long honest work after the
    last spend() is saved and costs GAP_S at most; a job the trial ran out on part-way is not."""

    def spent(self):
        """Seconds charged so far: what the server granted less what is still in hand."""
        self.settle()
        return self.server.used - licence._s.granted

    def test_a_long_photo_on_a_trial_with_time_left_is_saved_and_costs_gap_s_at_most(self):
        licence.start(wait=5)
        self.assertTrue(licence.spend())   # the photo's spend before the target is copied
        for work in (15, 40, 180):   # a slow computer, a large picture with an enhancer, a laptop asleep
            self.assertTrue(licence.spend(licence.SLACK_S))   # the processor's last spend()
            before = self.spent()
            self.now[0] += work
            self.assertTrue(licence.paid(), work)
            self.assertLessEqual(self.spent() - before, licence.GAP_S + 1e-9, work)
            self.assertGreater(licence._s.granted, 0, work)   # no debt

    def test_a_model_loaded_after_the_last_spend_loses_nothing_and_leaves_no_debt(self):
        licence.start(wait=5)
        self.assertTrue(licence.spend())
        self.assertTrue(licence.spend(licence.SLACK_S))   # the enhancer's spend(), then its model loads
        self.now[0] += 60
        self.assertTrue(licence.paid())   # the photo is saved
        self.settle()
        self.assertGreater(licence._s.granted, 0)   # no debt
        self.assertTrue(licence.spend(wait=False))   # the next Live click swaps at once
        self.assertLessEqual(self.server.used, 2 * licence.CHUNK_S)

    def test_a_job_the_trial_ran_out_on_part_way_is_not_paid(self):
        self.server.total = 10   # the last chunk
        licence.start(wait=5)
        self.assertTrue(licence.spend())
        swapped = []
        for _ in range(8):   # two seconds a face: the seventh is past the slack and stays as it came
            self.now[0] += 2
            swapped.append(licence.spend(licence.SLACK_S))
            self.settle()
        self.assertEqual(swapped, [True] * 6 + [False] * 2)
        self.assertFalse(licence.paid())

    def test_a_pause_still_costs_gap_s_at_most(self):
        licence.start(wait=5)
        self.assertTrue(licence.spend())
        self.now[0] += 30
        self.assertTrue(licence.spend())
        self.assertAlmostEqual(licence._s.granted, 10 - licence.GAP_S)


class RetryTest(Base):
    def test_one_failed_request_does_not_end_a_long_job(self):
        licence.start(wait=5)
        self.assertTrue(licence.spend())
        self.server.fail_next = 2   # the next two chunk requests get a 502
        answers = []
        for _ in range(600):   # a 60 s job at 10 frames a second
            self.now[0] += 0.1
            answers.append(licence.spend())
            self.settle()
        self.assertEqual(answers, [True] * 600)
        self.assertEqual(self.server.fail_next, 0)

    def test_a_good_answer_clears_the_wait_after_a_failure(self):
        licence.start(wait=5)
        self.assertTrue(licence.spend())
        self.now[0] += 1
        self.server.fail = True
        self.run_for(9)   # the chunks asked meanwhile fail; the last failure with under a second in hand
        self.assertGreater(licence._s.next_try, self.now[0] + 1)
        self.server.fail = False
        licence.retry()   # "Try again": the start-up question, granted nothing
        self.settle()
        asked = len(self.server.trials())
        licence.spend()
        self.settle()
        self.assertEqual(len(self.server.trials()), asked + 1)   # the next chunk is asked at once


class CodeTest(Base):
    def test_a_good_code_unlocks_and_is_kept(self):
        licence.start(wait=5)
        self.assertEqual(licence.activate(" " + GOOD.lower() + " "), (True, "Unlocked. Thank you."))
        self.assertEqual(self.server.calls[-1][1]["code"], GOOD.lower())   # sent as typed, trimmed
        self.assertEqual(licence.status()["state"], "licensed")
        self.assertEqual(licence.status()["message"], "Unlocked on this computer.")
        self.assertFalse(licence.locked())
        self.assertTrue(licence.spend())
        with open(licence.FILE) as f:
            kept = json.load(f)
        self.assertEqual(sorted(kept), ["payload", "sig"])
        self.assertEqual(os.listdir(os.path.dirname(licence.FILE)), ["licence.json"])   # no temp file left
        # the next start: the file alone, no request
        licence._reset()
        asked = len(self.server.calls)
        licence.start(wait=5)
        self.assertEqual(licence.status()["state"], "licensed")
        self.assertEqual(len(self.server.calls), asked)

    def test_refusals_say_why(self):
        licence.start(wait=5)
        for reason, said in licence.REFUSED.items():
            self.server.reason = reason
            self.assertEqual(licence.activate(GOOD), (False, said))
        self.server.reason = "something_new"
        self.assertEqual(licence.activate(GOOD), (False, licence.UNREACHED))
        self.server.reason = None
        self.assertEqual(licence.activate("WRONG-CODE"), (False, "That code is not known. Check it and try again."))
        self.server.fail = True
        self.assertEqual(licence.activate(GOOD), (False, licence.UNREACHED))
        self.assertEqual(licence.status()["state"], "trial")
        self.assertFalse(os.path.exists(licence.FILE))

    def test_a_code_is_checked_before_it_is_sent(self):
        for code in ("", "   ", "\u00a0\t\n", "X" * 65, None, 12345, "ABC\x00DEF", "ABC\u200bDEF"):
            self.assertEqual(licence.activate(code), (False, licence.REFUSED["unknown_code"]))
        self.assertEqual(self.server.calls, [])

    def test_whitespace_inside_a_code_is_dropped_before_it_is_checked(self):
        spaced = GOOD.replace("-", "\u00a0", 1).replace("-", "\t", 1).replace("-", "\r\n", 1)   # from a mail, a table
        self.assertEqual(licence.activate(" " + spaced + "\u3000"), (True, licence.UNLOCKED))
        self.assertEqual(self.server.calls[-1][1]["code"], GOOD.replace("-", ""))   # sent without them

    def test_licence_answers_that_must_not_be_believed(self):
        stranger = os.urandom(32)
        for name, shape in (("another computer", lambda p: {**p, "device": OTHER}),
                            ("another product", lambda p: {**p, "product": "otherapp"}),
                            ("old nonce", lambda p: {**p, "nonce": "0" * 32}),
                            ("a trial answer", lambda p: {**p, "kind": "trial"}),
                            ("licence id as text", lambda p: {**p, "licence": "7"}),
                            ("another key", lambda p: p)):
            self.server.shape = shape
            self.server.raw = None
            if name == "another key":
                payload = {"v": 1, "kind": "licence", "product": "faceswapper", "device": DEV, "licence": 7,
                           "until": None, "nonce": "will not match anyway"}
                self.server.raw = self.server.answer(payload, stranger)
            self.assertEqual(licence.activate(GOOD), (False, licence.UNREACHED), name)
            self.assertFalse(licence._s.licensed, name)
        self.assertFalse(os.path.exists(licence.FILE))

    def test_until(self):
        self.server.until = int(time.time()) - 10
        self.assertEqual(licence.activate(GOOD), (False, "That code is no longer valid."))
        self.server.until = int(time.time()) + 3600
        self.assertEqual(licence.activate(GOOD), (True, licence.UNLOCKED))

    def test_until_is_compared_with_the_answer_s_own_time_not_this_computer_s(self):
        self.server.until, self.server.at = 2_000_000, 2_000_001   # the server says it is past
        with patch.object(licence.time, "time", return_value=1_000_000):   # this computer's clock set back
            self.assertEqual(licence.activate(GOOD), (False, licence.REFUSED["code_off"]))
        self.assertFalse(os.path.exists(licence.FILE))

    def test_enter_checks_in_the_background(self):
        release = threading.Event()
        slow = Mock(side_effect=lambda url, body: (release.wait(5), self.server(url, body))[1])
        with patch.object(licence, "_http", slow):
            licence.enter(GOOD)
            self.assertTrue(licence.status()["busy"])
            licence.enter("ANOTHER")   # ignored while one is checked
            release.set()
            for _ in range(500):
                if not licence.status()["busy"]:
                    break
                time.sleep(0.01)
        self.assertEqual((licence.status()["busy"], licence.status()["note"]), (False, licence.UNLOCKED))
        self.assertEqual(licence.status()["state"], "licensed")
        self.assertEqual(slow.call_count, 1)

    def test_the_licence_file_is_written_whole_or_not_at_all(self):
        os.makedirs(os.path.dirname(licence.FILE))
        with open(licence.FILE, "w") as f:
            f.write("damaged")
        with patch.object(licence.os, "replace", side_effect=OSError("disk full")):
            self.assertEqual(licence.activate(GOOD), (True, licence.UNLOCKED))   # unlocked for this run all the same
        with open(licence.FILE) as f:
            self.assertEqual(f.read(), "damaged")
        self.assertEqual(os.listdir(os.path.dirname(licence.FILE)), ["licence.json"])


class FileTest(Base):
    def keep(self, **change):
        """A licence file as the server would have made it, with `change` in its payload."""
        payload = {"v": 1, "kind": "licence", "product": "faceswapper", "device": DEV, "nonce": "1" * 32,
                   "at": 0, "licence": 7, "until": None, **change}
        os.makedirs(os.path.dirname(licence.FILE), exist_ok=True)
        with open(licence.FILE, "wb") as f:
            f.write(self.server.answer(payload))

    def starts_licensed(self) -> bool:
        licence._reset()
        licence.start(wait=5)
        return licence.status()["state"] == "licensed"

    def test_a_good_file_needs_no_request(self):
        self.keep()
        self.server.fail = True   # offline for good
        for _ in range(3):
            self.assertTrue(self.starts_licensed())
            self.assertTrue(licence.spend())
        self.assertEqual(self.server.calls, [])   # a licence without an end: no request, ever

    def test_a_licence_with_an_end_is_checked_with_the_server_s_time_at_each_start(self):
        until = int(time.time()) + 3600
        self.keep(until=until)
        self.server.at = until - 100
        self.assertTrue(self.starts_licensed())
        self.assertEqual([a["want_s"] for a in self.server.trials()], [0])   # the time asked, no trial seconds
        self.assertEqual(self.server.used, 0)
        self.assertTrue(licence.spend())
        # Past its end by the server's time: over, whatever this computer's clock says. The trial answer decides.
        self.server.at = until
        with patch.object(licence.time, "time", return_value=until - 10 * 86400):
            self.assertFalse(self.starts_licensed())
        self.assertEqual(licence.status()["state"], "trial")
        self.assertTrue(licence.spend())   # the trial's own first chunk, as on any computer
        self.assertEqual(self.server.trials()[-1]["want_s"], licence.CHUNK_S)
        self.server.total = self.server.used
        self.assertFalse(self.starts_licensed())
        self.assertEqual(licence.status()["state"], "over")

    def test_a_licence_with_an_end_and_no_answer_is_offline_with_its_own_sentence(self):
        until = int(time.time()) + 3600
        self.keep(until=until)
        self.server.fail = True
        self.assertFalse(self.starts_licensed())
        self.assertEqual((licence.status()["state"], licence.status()["message"]), ("offline", licence.TIMED_OFFLINE))
        self.assertTrue(licence.status()["retry"])
        self.assertTrue(licence.locked())
        self.assertFalse(licence.spend())
        self.server.fail, self.server.at = False, until - 1
        licence.retry()
        self.settle()
        self.assertEqual(licence.status()["state"], "licensed")

    def test_a_licence_with_an_end_asks_the_time_even_when_spend_comes_first(self):
        self.keep(until=int(time.time()) + 3600)
        self.assertTrue(licence.spend())
        self.assertEqual([a["want_s"] for a in self.server.trials()], [0])
        self.assertEqual(licence.status()["state"], "licensed")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "no named pipes here")
    def test_a_named_pipe_in_the_licence_file_s_place_holds_nothing(self):
        os.makedirs(os.path.dirname(licence.FILE))
        os.mkfifo(licence.FILE)
        licence.start(wait=3)
        self.assertEqual(licence.status()["state"], "trial")

    def test_files_that_must_not_be_believed_are_ignored_not_deleted(self):
        cases = {
            "another computer": lambda: self.keep(device=OTHER),
            "another product": lambda: self.keep(product="otherapp"),
            "a trial answer": lambda: self.keep(kind="trial"),
            "past its end": lambda: self.keep(until=int(time.time()) - 1),
            "until as true": lambda: self.keep(until=True),
            "version 2": lambda: self.keep(v=2),
        }
        for name, make in cases.items():
            make()
            self.assertFalse(self.starts_licensed(), name)
            self.assertTrue(os.path.exists(licence.FILE), name)
        self.keep()
        with open(licence.FILE, "rb") as f:
            good = f.read()
        answer = json.loads(good)
        for name, data in (("payload edited", json.dumps({**answer, "payload": answer["payload"].replace(
                                '"until": null', '"until": 1}  ')}).encode()),
                           ("damaged", good[:-5]), ("empty", b""), ("not JSON", b"\x00\xff" * 10),
                           ("too long", good + b" " * licence.MOST_BYTES)):
            with open(licence.FILE, "wb") as f:
                f.write(data)
            self.assertFalse(self.starts_licensed(), name)
            with open(licence.FILE, "rb") as f:
                self.assertEqual(f.read(), data, name)   # left as it was
        self.assertEqual(licence.status()["state"], "trial")   # and the trial goes on

    def test_a_file_read_on_another_computer(self):
        self.keep()
        self.device = OTHER
        self.assertFalse(self.starts_licensed())


class HttpTest(unittest.TestCase):
    """The one function that goes on line, against a server of the test's own on 127.0.0.1."""

    def setUp(self):
        self.asked = []
        self.stop = threading.Event()
        self.addCleanup(self.stop.set)
        test = self

        class Answer(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                test.asked.append((self.path, self.headers["Content-Type"], body))
                if self.path == "/dribble":   # a byte now and then: each read waits less than TIMEOUT_S
                    self.send_response(200)
                    self.send_header("Content-Length", "40")
                    self.end_headers()
                    for _ in range(40):
                        if test.stop.wait(0.2):
                            return
                        self.wfile.write(b" ")
                        self.wfile.flush()
                    return
                code, data, extra = {"/ok": (200, b'{"fine": 1}', {}), "/away": (302, b"", {"Location": "/ok"}),
                                     "/big": (200, b"x" * (licence.MOST_BYTES + 1), {}),
                                     "/edge": (200, b"x" * licence.MOST_BYTES, {}),
                                     "/broken": (500, b"oops", {})}[self.path]
                self.send_response(code)
                for k, v in extra.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):   # where urllib would go after a redirect
                test.asked.append((self.path, None, b""))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def test_a_plain_answer(self):
        self.assertEqual(licence._http(self.base + "/ok", b'{"v": 1}'), b'{"fine": 1}')
        self.assertEqual(self.asked, [("/ok", "application/json", b'{"v": 1}')])
        self.assertEqual(len(licence._http(self.base + "/edge", b"{}")), licence.MOST_BYTES)

    def test_no_redirect_is_followed(self):
        with self.assertRaises(OSError):
            licence._http(self.base + "/away", b"{}")
        self.assertEqual([path for path, _, _ in self.asked], ["/away"])

    def test_at_most_8_kB_is_read(self):
        with self.assertRaises(OSError):
            licence._http(self.base + "/big", b"{}")

    def test_a_request_ends_within_twice_the_timeout_whatever_trickles_in(self):
        with patch.object(licence, "TIMEOUT_S", 0.5):
            began = time.monotonic()
            with self.assertRaises(OSError):
                licence._http(self.base + "/dribble", b"{}")
            self.assertLess(time.monotonic() - began, 2.5)   # 8 s of bytes otherwise

    def test_another_status_is_no_answer(self):
        with self.assertRaises(OSError):
            licence._http(self.base + "/broken", b"{}")

    def test_at_most_8_requests_left_behind_then_none_starts_until_they_end(self):
        release, posted = threading.Event(), []

        def held(url, body):
            posted.append(url)
            release.wait(30)
            return b"{}"

        self.addCleanup(release.set)
        with patch.object(licence, "TIMEOUT_S", 0.05), patch.object(licence, "_post", held), \
                patch.object(licence, "_behind", []):
            for _ in range(licence.MOST_BEHIND):
                with self.assertRaises(OSError):
                    licence._http("http://127.0.0.1:9/v1/trial", b"{}")
            behind = list(licence._behind)
            self.assertEqual(len(behind), 8)
            threads = threading.active_count()
            began = time.monotonic()
            with self.assertRaisesRegex(OSError, "timed out"):
                licence._http("http://127.0.0.1:9/v1/trial", b"{}")   # the 9th
            self.assertLess(time.monotonic() - began, 0.05)   # at once, not after 2 * TIMEOUT_S
            self.assertEqual((len(posted), threading.active_count()), (8, threads))   # no new request, no thread
            release.set()
            for worker in behind:
                worker.join(5)
            self.assertEqual(licence._http("http://127.0.0.1:9/v1/trial", b"{}"), b"{}")   # out again
            self.assertEqual(len(posted), 9)


class LicensedTest(unittest.TestCase):
    def test_tests_licensed_makes_no_request_no_file_no_thread_and_survives_a_reset(self):
        script = r"""
import json, sys, threading
sys.path.insert(0, sys.argv[1] + "/tests")
import licensed  # noqa
from modules import licence
seen = []
def hook(event, args):
    if event == "open" and not str(args[0]).endswith((".py", ".pyc")) or event in (
            "subprocess.Popen", "socket.connect", "socket.getaddrinfo", "_thread.start_new_thread"):
        seen.append([event, str(args[0]) if args else ""])
sys.addaudithook(hook)
licence._http = None   # any request would fail loudly
answers = [licence.spend(), licence.locked(), licence.status()["state"]]
licence.start(wait=1)
licence.retry()
licence._reset()
answers += [licence.spend(), licence.locked(), licence.status()["state"], threading.active_count()]
print(json.dumps([seen, answers]))
"""
        out = subprocess.run([sys.executable, "-c", script, ROOT], stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, timeout=60, cwd=tempfile.gettempdir(), check=True).stdout
        self.assertEqual(json.loads(out.strip().splitlines()[-1]),
                         [[], [True, False, "licensed", True, False, "licensed", 1]])


if __name__ == "__main__":
    unittest.main()
