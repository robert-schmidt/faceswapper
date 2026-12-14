"""The trial and the licence: whether a face may be swapped on this computer.

Every feature works for the trial's 5 minutes in total, counted by the server
per computer, so reinstalling the app or deleting its folder does not give the
time back. After that a code bought from the owner unlocks this computer for
good: the server's signed answer is kept as the licence file and checked on
every start, with no request. A licence with an end date is the exception: it
is compared at every start with the server's signed time, never with this
computer's clock, which its user can set back.

No face is swapped on seconds the server has not granted: until the first
seconds of a run are in, spend() asks for them and waits (see spend()).

The server signs every answer with an Ed25519 key only it holds; the public
keys are in KEYS below. An answer that does not verify, for this product, this
computer and the question just asked, counts as no answer: it never unlocks
anything and never ends the trial. Someone who edits these files can remove
the lock; that is accepted. Nothing here reads an environment variable or
anything else the user could set from outside to unlock or reset it.

Importing this module does nothing: no file is read, no request made, no
thread or program started. That begins with start(), or the first spend().
"""
import base64
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

from modules.metadata import version as VERSION

SERVER = "https://chronic.ro/api/licence"   # without a trailing slash
PRODUCT = "faceswapper"
BUY = "https://chronic.ro/apps?app=faceswapper"   # where a code is asked for; the dialogs link to it
HELP = "https://github.com/robert-schmidt/faceswapper"   # where to ask for help; the dialogs link to it
KEYS: "tuple[str, ...]" = ("49d97d806693090a466d01970fad15345c09a3754c5122853750d3de19ffc45f",)
# the server's Ed25519 public keys, 64 hex each; an answer signed by any of them is good (this one: chronic.ro's,
# made 2026-12-14, shown by GET /v1/key)
if sys.platform == "darwin":
    _FOLDER = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
elif sys.platform == "win32":
    _FOLDER = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
else:
    _FOLDER = os.path.join(os.path.expanduser("~"), ".config")
FILE = os.path.join(_FOLDER, "faceswapper", "licence.json")   # where the folder is only says where a signed
                                                              # licence is looked for: it cannot unlock or reset
TOTAL_S = 300        # shown before the server has answered
CHUNK_S = 10
GAP_S = 2.0          # a pause longer than this between two frames costs this much, not the whole pause; also how
                     # far work may run ahead of the next chunk, once this run holds granted seconds
SLACK_S = 2.0        # how far the swap itself lets the clock run over, so the frame a loop began is finished
TIMEOUT_S = 5.0      # for each wait of one request (connect, each read); a whole request ends within twice this.
                     # A failed one is not repeated sooner than this either (after about 1 s while seconds are in
                     # hand), and spend() waits at most this plus a second for the first seconds of a run
MOST_BEHIND = 8      # requests left behind past their deadline that may be alive at once; then _http starts none
MOST_BYTES = 8192    # of an answer and of the licence file
OS = {"darwin": "mac", "win32": "win"}.get(sys.platform, "linux")

TRIAL = "Trial: {} left."
CHECKING = "Checking the licence…"
OVER = "The trial time is used up. Enter a code to keep using faceswapper."
OFFLINE = ("faceswapper could not reach its licence server. The trial needs the internet: check the connection "
           "and try again.")   # not "or enter a code": a code is checked by the same server
TIMED_OFFLINE = ("This licence has an end date and is checked with the licence server at each start. faceswapper "
                 "could not reach it: check the connection and try again.")
NO_SERVER = ("This copy of faceswapper has no licence server set. Update faceswapper, or ask for help on its "
             "GitHub page.")
NO_DEVICE = ("faceswapper could not read this computer's identifier, so it cannot be unlocked here. Quit and open "
             "it again; if that does not help, ask for help on its GitHub page.")
_NO_RETRY = (NO_SERVER, NO_DEVICE)   # "Try again" is not offered for these: see status()["retry"]
LICENSED = "Unlocked on this computer."
UNLOCKED = "Unlocked. Thank you."
UNREACHED = "The licence server could not be reached. Check the connection and try again."
REFUSED = {
    "unknown_code": "That code is not known. Check it and try again.",
    "code_off": "That code is no longer valid.",
    "too_many_computers": "That code is already in use on as many computers as it allows.",
    "too_many_tries": "Too many tries. Wait an hour and try again.",
    "too_many_new_computers": ("Too many computers started a trial from this network today. Try again tomorrow, "
                               "or enter a code."),
    "bad_request": "The licence server did not understand this version of faceswapper. Update it and try again.",
}

_clock = time.monotonic   # tests stand in for it


class Over(BaseException):
    """Raised by the loops of a file job when the time is out. A BaseException, like asyncio.CancelledError,
    because every loop of a file job swallows Exception and carries on with unswapped frames."""


class _State:
    """Everything that changes while the program runs. The class's values are those of a fresh start: _reset()
    makes a new one, and tests/licensed.py sets the class's `licensed`, so a reset keeps a test licensed."""
    licensed = False   # a good licence file, or a code accepted in this run
    started = False    # start(), spend() or retry() was called
    looked = False     # the licence file was read
    fetching = False   # a trial request is on its way (at most one)
    answered = False   # the server gave a good trial answer in this run
    got = False        # it granted seconds (grant_s above 0) in this run; until then spend() says no
    until = None       # the end of the licence in FILE, while the server's time has not yet said whether it is past
    granted = 0.0      # seconds the server granted that are not spent yet; a little under 0 while a frame runs over
    left = 0           # the server's left_s: what it has not granted yet
    total = TOTAL_S
    last = None        # when spend() last said yes, by _clock
    failed = ""        # why the last trial request failed, as the sentence to show; "" when it did not
    next_try = 0.0     # no request starts by itself before this, by _clock
    busy = False       # a code is being checked
    note = ""          # what the last code check said


_s = _State()
_lock = threading.Lock()
_done = threading.Condition(_lock)   # told when a trial request ends
_dev = None                          # device(), once read
_dev_lock = threading.Lock()
_behind = []                         # the threads of requests _http left behind past their deadline
_behind_lock = threading.Lock()


def _reset() -> None:
    """Puts the module back to the state it has just after import, for tests. Threads still running from before
    write into the old state, which nothing reads any more."""
    global _s, _dev
    with _lock:
        _s, _dev = _State(), None


# Ed25519 verification, RFC 8032 section 5.1.7, after the reference code in its section 6. Strict: 32-byte key,
# 64-byte signature, S below the group order, both points decoded as in 5.1.3 (y below p, a square root that
# exists, no "negative zero"), and the group equation checked with the cofactor: [8][S]B = [8]R + [8][k]A.
_P = 2 ** 255 - 19
_Q = 2 ** 252 + 27742317777372353535851937790883648493   # the group order
_D = -121665 * pow(121666, _P - 2, _P) % _P
_ROOT_M1 = pow(2, (_P - 1) // 4, _P)


def _add(a, b):
    """Two points in extended coordinates (X, Y, Z, T) added."""
    p, q = (a[1] - a[0]) * (b[1] - b[0]) % _P, (a[1] + a[0]) * (b[1] + b[0]) % _P
    r, s = 2 * a[3] * b[3] * _D % _P, 2 * a[2] * b[2] % _P
    e, f, g, h = q - p, s - r, s + r, q + p
    return e * f % _P, g * h % _P, f * g % _P, e * h % _P


def _times(n: int, point):
    total = (0, 1, 1, 0)
    while n:
        if n & 1:
            total = _add(total, point)
        point, n = _add(point, point), n >> 1
    return total


def _x(y: int, sign: int):
    """The x of a point with this y and this low bit of x, or None when there is none."""
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = x * _ROOT_M1 % _P
    if (x * x - x2) % _P:
        return None
    if x == 0 and sign:
        return None
    return _P - x if x & 1 != sign else x


def _point(data: bytes):
    """The point 32 bytes encode (section 5.1.3), or None when they encode none."""
    number = int.from_bytes(data, "little")
    y = number & ((1 << 255) - 1)
    x = _x(y, number >> 255)
    return None if x is None else (x, y, 1, x * y % _P)


_B = _point((4 * pow(5, _P - 2, _P) % _P).to_bytes(32, "little"))


def _verify(key: bytes, message: bytes, signature: bytes) -> bool:
    """True when `signature` is `key`'s Ed25519 signature of `message`."""
    if len(key) != 32 or len(signature) != 64:
        return False
    a, r = _point(key), _point(signature[:32])
    s = int.from_bytes(signature[32:], "little")
    if a is None or r is None or s >= _Q:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + key + message).digest(), "little") % _Q
    left, right = _times(8 * s, _B), _times(8, _add(r, _times(k, a)))
    return (left[0] * right[2] - right[0] * left[2]) % _P == 0 and (left[1] * right[2] - right[1] * left[2]) % _P == 0


# The computer's identifier. It survives reinstalling the app and deleting its data.
_FILLERS = ("00000000-0000-0000-0000-000000000000", "FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF",
            "03000200-0400-0500-0006-000700080009")   # what boards without a real UUID report


def _smbios_uuid(raw: bytes) -> str:
    """The system UUID in what GetSystemFirmwareTable('RSMB') returns, as Windows shows it, or "". The buffer is
    8 bytes of header (the last 4 the table's length), then structures: type, length of the formatted part,
    handle, the rest of that part, then its strings, ended by two zero bytes. Type 1 has the UUID at offset 8,
    its first three fields little-endian. Pure, so a test can feed it a made-up table."""
    if len(raw) < 8:
        return ""
    table = raw[8:8 + int.from_bytes(raw[4:8], "little")]
    at = 0
    while at + 4 <= len(table):
        kind, length = table[at], table[at + 1]
        if length < 4 or kind == 127:
            break
        if kind == 1:
            if length < 24 or at + 24 > len(table):
                break
            text = str(uuid.UUID(bytes_le=bytes(table[at + 8:at + 24]))).upper()
            return "" if text in _FILLERS else text
        end = table.find(b"\0\0", at + length)
        if end < 0:
            break
        at = end + 2
    return ""


def _windows_raw() -> str:
    """The SMBIOS system UUID, else the MachineGuid Windows made at its install. Through ctypes and winreg, not a
    child program: one started while the engine's thread waits on the app's pipe hangs (engine._own_the_pipe)."""
    try:
        import ctypes
        get = ctypes.windll.kernel32.GetSystemFirmwareTable
        get.restype, get.argtypes = ctypes.c_uint, [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
        rsmb = int.from_bytes(b"RSMB", "big")
        size = get(rsmb, 0, None, 0)
        if 0 < size <= 1 << 20:
            buffer = ctypes.create_string_buffer(size)
            got = get(rsmb, 0, buffer, size)
            if 0 < got <= size:
                text = _smbios_uuid(buffer.raw[:got])
                if text:
                    return text
    except Exception:
        pass
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                        winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
        return str(winreg.QueryValueEx(key, "MachineGuid")[0])


def _raw() -> str:
    if sys.platform == "darwin":
        out = subprocess.run(["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, errors="replace", timeout=5).stdout
        found = re.search(r'"IOPlatformUUID" = "([0-9A-Fa-f-]{36})"', out)
        return found.group(1) if found else ""
    if sys.platform == "win32":
        return _windows_raw()
    with open("/etc/machine-id", encoding="ascii") as f:
        text = f.read(100).strip()
    return text if re.fullmatch(r"[0-9a-f]{32}", text) else ""


def device() -> str:
    """This computer's identifier, sha256 of what the system calls it, in lowercase hex; "" when it cannot be
    read. Read once per run once it was read; a read that failed is tried again at the next call, so that a
    later request (a code, a new start of the check) really tries."""
    global _dev
    with _dev_lock:
        if not _dev:
            try:
                raw = _raw().strip()
            except Exception:
                raw = ""
            ok = 0 < len(raw) <= 200 and raw.upper() not in _FILLERS
            _dev = hashlib.sha256(f"faceswapper/1|{raw}".encode()).hexdigest() if ok else ""
        return _dev


# Talking to the server.
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None   # urllib then raises the 3xx as an error


def _http(url: str, body: bytes) -> bytes:
    """POSTs `body` as JSON to `url` and returns the answer: status 200 only, no redirect followed, at most
    MOST_BYTES; raises otherwise. The one function that goes on line: tests stand in for it.

    The whole request ends within 2 * TIMEOUT_S. TIMEOUT_S alone bounds each wait of the socket, so a proxy, a
    TLS handshake or an answer that sends a byte every few seconds would hold the request, and with it the
    trial's state, the code check and "Try again", for ever. Past the deadline the request is left to its daemon
    thread (its answer is thrown away) and counts as no answer. While MOST_BEHIND of those are still alive, no
    new request starts: each holds a thread and a socket, Live asks again every few seconds while the server is
    not reached, and an app started from the Dock may have 256 open files."""
    # ponytail: the count is bounded, not the sockets: a thread left behind keeps its socket for as long as the
    # link trickles. Closing that socket from here would need http.client in place of urllib. Callers at the same
    # moment may each pass the check; there are two at most (the trial's request, a code check).
    with _behind_lock:
        _behind[:] = [t for t in _behind if t.is_alive()]
        if len(_behind) >= MOST_BEHIND:
            raise OSError("timed out")
    done = {}

    def call():
        try:
            done["data"] = _post(url, body)
        except BaseException as error:
            done["error"] = error

    worker = threading.Thread(target=call, name="licence request", daemon=True)
    worker.start()
    worker.join(2 * TIMEOUT_S)
    if worker.is_alive():
        with _behind_lock:
            _behind.append(worker)
        raise OSError("timed out")
    if "error" in done:
        raise done["error"]
    return done["data"]


def _post(url: str, body: bytes) -> bytes:
    """_http's request itself."""
    from modules.model_downloader import _ssl_context   # certifi and the system's certificates, always verified
    local = url.startswith("http://127.0.0.1")
    opener = urllib.request.build_opener(_NoRedirect(), urllib.request.ProxyHandler({}) if local else
                                         urllib.request.HTTPSHandler(context=_ssl_context()))
    request = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    try:
        with opener.open(request, timeout=TIMEOUT_S) as answer:
            if answer.status != 200:
                raise OSError(f"status {answer.status}")
            data = answer.read(MOST_BYTES + 1)
    except urllib.error.HTTPError as error:   # another status, a redirect included
        error.close()
        raise OSError(f"status {error.code}") from None
    if len(data) > MOST_BYTES:
        raise OSError("answer too long")
    return data


def _number(value) -> bool:
    return type(value) is int   # JSON's true is not 1 here


def _good_key(key: str, message: bytes, signature: bytes) -> bool:
    try:
        return len(key) == 64 and _verify(bytes.fromhex(key), message, signature)
    except ValueError:
        return False


def _verified(answer, dev: str) -> dict:
    """The payload of {"payload", "sig"} when its signature is good and it is version 1, for this product and
    this computer; raises otherwise. The signature is checked first, the JSON read second."""
    if not isinstance(answer, dict) or not isinstance(answer.get("payload"), str) or \
            not isinstance(answer.get("sig"), str):
        raise ValueError("not an answer")
    message = answer["payload"].encode("utf-8")
    signature = base64.b64decode(answer["sig"], validate=True)
    if not any(_good_key(key, message, signature) for key in KEYS):
        raise ValueError("bad signature")
    payload = json.loads(message)
    if not isinstance(payload, dict) or not _number(payload.get("v")) or payload["v"] != 1 or \
            payload.get("product") != PRODUCT or payload.get("device") != dev:
        raise ValueError("not for this product or this computer")
    return payload


def _ask(path: str, fields: dict, dev: str) -> "tuple[dict, dict]":
    """One question to the server: the answer as sent and its payload, once both check, nonce included."""
    if not (SERVER.startswith("https://") or re.fullmatch(r"http://127\.0\.0\.1(:\d{1,5})?(/[^?#]*)?", SERVER)):
        raise ValueError("only https, or http to this computer")
    nonce = secrets.token_hex(16)
    body = {"v": 1, "product": PRODUCT, "device": dev, "nonce": nonce, "version": VERSION, "os": OS, **fields}
    answer = json.loads(_http(SERVER + path, json.dumps(body).encode()))
    payload = _verified(answer, dev)
    if payload.get("nonce") != nonce:
        raise ValueError("an answer to another question")
    return answer, payload


def _licence(payload: dict) -> bool:
    """A licence, with no end ("until" null) or with one as a number. This computer's clock is never asked
    whether that end is past: the server's signed time is (_fetch, activate)."""
    until = payload.get("until")
    return payload.get("kind") == "licence" and _number(payload.get("licence")) and (until is None or _number(until))


def _read_file(dev: str):
    """The payload of the licence in FILE for this product and this computer, or None. A file that holds none is
    left where it is: a code entered later replaces it. Only a regular file is read (opened without blocking,
    then checked): a named pipe put there would hold the check for ever."""
    try:
        handle = os.open(FILE, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(handle, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            data = f.read(MOST_BYTES + 1)
        if len(data) > MOST_BYTES:
            return None
        payload = _verified(json.loads(data), dev)
        return payload if _licence(payload) else None
    except Exception:
        return None


def _write_file(answer: dict) -> None:
    """Keeps the server's answer as the licence file, whole or not at all (a temp file, then os.replace)."""
    folder = os.path.dirname(FILE)
    try:
        os.makedirs(folder, exist_ok=True)
        handle, temp = tempfile.mkstemp(dir=folder, prefix=".licence-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as f:
                json.dump({"payload": answer["payload"], "sig": answer["sig"]}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, FILE)
        except BaseException:
            os.remove(temp)
            raise
    except OSError:
        pass   # unlocked for this run all the same; the next start asks for the code again (no further place used)


# The trial.
def _want(s: _State, seconds: int, now: bool = False) -> None:
    """Starts a trial request in the background unless one is on its way, the computer is licensed, or (unless
    `now`) the last one failed under TIMEOUT_S ago. Called with _lock held."""
    if s.fetching or s.licensed or (not now and _clock() < s.next_try):
        return
    threading.Thread(target=_fetch, args=(s, seconds), name="licence", daemon=True).start()
    s.fetching = True   # the thread cannot end before this: it needs _lock to


def _trial_good(payload: dict, want: int) -> bool:
    return payload.get("kind") == "trial" and all(_number(payload.get(k)) for k in ("grant_s", "left_s", "total_s")) \
        and 0 <= payload["grant_s"] <= want and payload["left_s"] >= 0 and payload["total_s"] >= 0


def _fetch(s: _State, want: int) -> None:
    """A trial request's thread: reads the licence file the first time the identifier is known; without a
    licence that settles it, asks the server for `want` seconds.

    A licence without an end unlocks from the file alone, with no request, offline for good. One with an end
    ("until") counts only when the server's time is before it: the trial question is asked with want_s 0, and
    the signed "at" of its answer, bound to this request's nonce, is that time. Past the end, the answer decides
    as for any other computer; with no answer the state is offline, with a sentence of its own."""
    failed, payload, unlocked, ended = "", None, False, False
    try:
        dev = device()
        if dev and not s.looked:
            s.looked = True
            held = _read_file(dev)
            if held is not None and held.get("until") is None:
                unlocked = True
                return
            if held is not None:
                s.until = held["until"]   # read by this thread alone, until the server's time has settled it
        if not dev:
            failed = NO_DEVICE
        elif not SERVER or not KEYS:
            failed = NO_SERVER
        else:
            until = s.until
            if until is not None:
                failed, want = TIMED_OFFLINE, 0   # the question is the time, not trial seconds
            else:
                failed = OFFLINE
            payload = _ask("/v1/trial", {"want_s": want}, dev)[1]
            if until is not None:
                at = payload.get("at")
                if _number(at) and at < until:
                    unlocked, failed, payload = True, "", None
                    return
                ended, failed = True, OFFLINE   # the licence is over: the trial answer decides
            reason = payload.get("reason")
            if payload.get("kind") == "refused" and isinstance(reason, str) and reason in REFUSED:
                failed, payload = REFUSED[reason], None
            elif _trial_good(payload, want):
                failed = ""
            else:
                payload = None
    except Exception:
        payload = None
    finally:
        with _lock:
            if unlocked:
                s.licensed = True
            if ended:
                s.until = None
            if payload is not None:
                s.granted += payload["grant_s"]
                s.got = s.got or payload["grant_s"] > 0
                s.left, s.total, s.answered = payload["left_s"], payload["total_s"], True
                s.next_try = 0.0   # a failure before this one no longer holds the next chunk back
            elif failed:
                # One failed request must not end a long job that still holds seconds: try again in about a
                # second while they last, else not sooner than TIMEOUT_S.
                s.next_try = _clock() + (1.0 if s.granted > 1.0 else TIMEOUT_S)
            s.failed = failed
            s.fetching = False
            _done.notify_all()


def _state(s: _State) -> "tuple[str, str]":
    """The state's name and its sentence. Called with _lock held."""
    if s.licensed:
        return "licensed", LICENSED
    if s.granted > 0 or (s.answered and s.left > 0 and not s.failed):
        return "trial", TRIAL.format(_mss(_left(s)))
    if s.failed:
        return "offline", s.failed
    if s.answered:
        return "over", OVER
    return "checking", CHECKING


def _left(s: _State) -> int:
    return int(max(s.granted, 0)) + s.left


def _mss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def start(wait: float = 0.0) -> None:
    """Once at program start: reads FILE and, without a good licence, asks the server what is left, in the
    background; waits up to `wait` seconds for that. Safe to call again: asks again when no answer came."""
    with _lock:
        s = _s
        if not s.started:
            s.started = True
            _want(s, 0, now=True)
        elif not s.answered:
            _want(s, 0)
        if wait > 0:
            _done.wait_for(lambda: s.licensed or not s.fetching, timeout=wait)


def spend(slack: float = 0.0, wait: bool = True) -> bool:
    """One more moment of work. Counts the time since the last call that said yes (at most GAP_S) against the
    seconds the server granted, asks for the next chunk in the background when under half a chunk is left, and
    says whether work may go on: licensed, or more than -slack seconds were left before this call's time was
    taken off. Never raises; calls from several threads at once count the time once. Licensed, it is one flag
    read and takes no lock.

    No yes on seconds the server has not granted: until this run holds some, while an answer that decides is on
    its way or can be asked for (the start-up answer, or the first chunk while the trial has time left and the
    server has not just failed), spend() asks for it and waits, up to TIMEOUT_S plus a second, and says yes only
    once seconds were granted. So a request held back, dropped or too slow gives nothing for free, and a slow
    server does not end the first Live. With wait=False it asks but does not wait (says no meanwhile, with
    status()["checking"] true): for the window's own thread, which must not freeze. Once seconds were granted in
    this run, spend() never waits."""
    if _s.licensed:
        return True
    return _spend(slack, wait)


def paid(slack: float = SLACK_S) -> bool:
    """The check at the end of a file job (after a photo, after a video's last frames), counted exactly as
    spend(slack): a swap that ran out of time left its photo or frame as it came, and without this check nothing
    after it would stop the job from being saved as if whole. It does not charge all the time since the last yes,
    because that threw honest work away: a photo with more than about 14 s of work after its last spend() (a slow
    computer, a large picture with an enhancer, a model loaded or downloaded on first use, the program paused, a
    laptop asleep) was never saved during the trial, each try cost 10 s, and the debt ate later chunks. So a single
    slow frame costs GAP_S at most, which is accepted."""
    return spend(slack)


def _first_grant(s: _State, wait: bool) -> None:
    """spend() before this run holds granted seconds: asks for them when an answer that decides can come and,
    with `wait`, waits for it, up to TIMEOUT_S plus a second in all (real time: _clock may be stood in for).
    Called with _lock held; waiting lets it go."""
    until = None
    while not (s.got or s.licensed):
        if not s.started:
            s.started = True
            _want(s, CHUNK_S, now=True)
        elif not s.fetching and s.answered and s.left > 0 and not s.failed:
            _want(s, CHUNK_S, now=True)
        if not (wait and s.fetching):
            return
        if until is None:
            until = time.monotonic() + TIMEOUT_S + 1.0
        left = until - time.monotonic()
        if left <= 0:
            return
        _done.wait(left)


def _spend(slack: float, wait: bool) -> bool:
    try:
        with _lock:
            s = _s
            if not s.got:
                _first_grant(s, wait)
            if s.licensed:
                return True
            now = _clock()   # read under the lock (after any wait), so the intervals of all threads follow each other
            # Run over only once the server granted seconds in this run: by `slack`, and while it still has
            # seconds for this computer, by up to GAP_S more while the next chunk is on its way. What runs over is
            # taken from the next chunk.
            floor = 0.0
            if s.got:
                floor = -slack - (GAP_S if s.left > 0 and not s.failed else 0.0)
            before = s.granted
            if s.last is not None:
                s.granted -= min(max(now - s.last, 0.0), GAP_S)
            ok = before > floor
            s.last = now if ok else None
            if s.granted < CHUNK_S / 2 and (s.left > 0 or not s.answered):
                _want(s, CHUNK_S)
            return ok
    except Exception:
        return False


def locked() -> bool:
    """Nothing may be started now: not licensed and no trial time left (also while the first answer is on its
    way)."""
    if _s.licensed:
        return False
    with _lock:
        return _state(_s)[0] not in ("licensed", "trial")


def status() -> dict:
    """What the windows show, cheap enough for twice a second, from any thread. "retry": whether "Try again" can
    help when the state is offline (not with no licence server set or no identifier). "checking": a trial
    request is on its way (Try again then shows that it works)."""
    with _lock:
        s = _s
        state, message = _state(s)
        left = _left(s) if state != "licensed" and (s.answered or s.granted > 0) else None
        return {"state": state, "left_s": left, "total_s": s.total, "message": message, "busy": s.busy,
                "note": s.note, "retry": s.failed not in _NO_RETRY, "checking": s.fetching, "buy": BUY,
                "help": HELP}


def activate(code) -> "tuple[bool, str]":
    """Asks the server to unlock this computer with `code` (blocks up to 2 * TIMEOUT_S). On success writes FILE
    and everything is unlocked at once. Never raises. Every whitespace inside the code is dropped first (a
    non-breaking space or a tab from a mail, a line break pasted into the field), as the server would."""
    code = "".join(code.split()) if isinstance(code, str) else ""
    if not code or len(code) > 64 or not code.isprintable():
        return False, REFUSED["unknown_code"]
    dev = device()
    if not dev:
        return False, NO_DEVICE
    if not SERVER or not KEYS:
        return False, NO_SERVER
    try:
        answer, payload = _ask("/v1/activate", {"code": code}, dev)
    except Exception:
        return False, UNREACHED
    reason = payload.get("reason")
    if payload.get("kind") == "refused":
        return False, REFUSED.get(reason, UNREACHED) if isinstance(reason, str) else UNREACHED
    if payload.get("kind") != "licence" or not _number(payload.get("licence")):
        return False, UNREACHED
    until, at = payload.get("until"), payload.get("at")
    if not _licence(payload) or (until is not None and not (_number(at) and at < until)):
        return False, REFUSED["code_off"]   # past its end by the server's own signed time
    _write_file(answer)
    with _lock:
        _s.licensed = True
        _done.notify_all()
    return True, UNLOCKED


def enter(code) -> None:
    """activate() in the background, for the windows: status()["busy"] while it runs, then status()["note"]."""
    with _lock:
        s = _s
        if s.busy:
            return
        s.busy, s.note = True, ""

    def check():
        ok, said = activate(code)
        with _lock:
            s.busy, s.note = False, said

    try:
        threading.Thread(target=check, name="licence code", daemon=True).start()
    except RuntimeError:   # no thread could be started
        with _lock:
            s.busy, s.note = False, UNREACHED


def retry() -> None:
    """Asks the server again now (the "Try again" button)."""
    with _lock:
        _s.started = True
        _want(_s, 0, now=True)
