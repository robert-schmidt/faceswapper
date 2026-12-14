"""A cloud model in place of the swap on this computer.

Reactor (reactor.inc) runs real-time video models and has a Python client,
reactor-sdk. Two of its models replace the person on camera with the person in
one photo, which is what Decart's Lucy does. (Lucy itself: signing up at
Decart did not work for us in December 2026, and fal.ai drops it on 2026-12-27.
fal's named replacement, Eden Live, restyles the whole picture and takes no
photo of a person.)

Nothing here is loaded unless a cloud model is chosen, and reactor-sdk and
keyring are a separate install (requirements-cloud.txt).

The user pays Reactor from their own account for every second from the moment
a session is ready until it is ended. So a session is always ended (the
finally in _session()), it is capped on Reactor's side as well
(max_session_duration_seconds), and Reactor ends one whose client has vanished
after 30 seconds.
"""
import asyncio
import importlib.util
import os
import queue
import re
import time
from typing import Any, Callable

import cv2
import numpy as np

from modules import imread_unicode, licence

# Per second of session, from https://api.reactor.inc/pricing on 2026-12-13.
# ponytail: fixed here; read that endpoint at start if the prices move often.
MODELS = {
    "reactor/xmax-x2-1": {
        "name": "XMAX X2.1", "usd_per_s": 0.0017, "camera": "source",
        "note": "Its maker publishes no delay or picture size for this version."},
    "reactor/vidu-s2-editing": {
        "name": "Vidu S2-Editing", "usd_per_s": 0.0070, "camera": "camera",
        "note": ("No delay is published for this version (its maker gives about 2.3 seconds for its "
                 "newer one); the picture is 952 x 544.")},
}
# What XMAX X2.1 is told to do with the photo (Vidu takes no text).
PROMPT = ("Replace the person in the video with the person from the reference image. "
          "Preserve the pose, the movement, the facial expression and the mouth movement. "
          "Keep the background and the camera unchanged.")
MINUTES = (5, 10, 30, 60)       # "Stop by itself after": the choices in the window
KEYS_PAGE = "https://reactor.inc/dashboard"
KEY_ENV = "REACTOR_API_KEY"
SAY_COST_EVERY_S = 15.0
END_WAIT_S = 10.0    # for Reactor to confirm the end of a session: the window waits for it
PHOTO_SIDE = 2048    # the long side of the photo as sent: far under Vidu's 10 MB
_KEYCHAIN = ("faceswapper", "reactor-api-key")
_key_for_this_run = ""


def installed() -> bool:
    return importlib.util.find_spec("reactor_sdk") is not None


def per_minute(model: str) -> float:
    return MODELS[model]["usd_per_s"] * 60


def _find_key() -> "tuple[str, str]":
    """The user's Reactor key and where it is from: "environment", "keychain",
    "this run" (entered, with no keychain to keep it in) or ""."""
    value = os.environ.get(KEY_ENV, "").strip()
    if value:
        return value, "environment"
    try:
        import keyring
        value = keyring.get_password(*_KEYCHAIN) or ""
    except Exception:  # no keyring installed, or no keychain on this computer
        value = ""
    if value:
        return value, "keychain"
    return _key_for_this_run, "this run" if _key_for_this_run else ""


def key() -> str:
    return _find_key()[0]


def key_source() -> str:
    return _find_key()[1]


def keep_key(value: str) -> bool:
    """Keeps the key in the computer's keychain ("" forgets it); never in the
    settings file, which is plain text in the app's folder. False when there
    is no keychain: the key then lasts until the app is closed."""
    global _key_for_this_run
    _key_for_this_run = value = value.strip()
    try:
        import keyring
        if value:
            keyring.set_password(*_KEYCHAIN, value)
        elif keyring.get_password(*_KEYCHAIN):
            keyring.delete_password(*_KEYCHAIN)
        return True
    except Exception:
        return False


def _plain(error: BaseException) -> str:
    """Reactor's answer in a line the window can show."""
    text = " ".join(str(error).split()) or type(error).__name__
    status = getattr(error, "status", None)
    if status is None:  # the key check has the status in its text only
        found = re.search(r"token: (\d{3})\b", text)
        status = int(found.group(1)) if found else None
    if status == 401:
        return f"Reactor did not accept the key. Copy it again from {KEYS_PAGE} (API Keys). ({text[:200]})"
    if status == 402:
        return ("Reactor refused this for a payment reason (no balance left, the key's spending "
                f"limit, or billing not set up). See {KEYS_PAGE}. ({text[:200]})")
    if status == 403:
        return f"Reactor refused this. ({text[:200]})"
    return text[:300]


def check_key(value: str, model: str) -> str:
    """"" when Reactor accepts the key for this model, else why not. Free: it
    asks for a one-minute token and starts no session."""
    if not value.isascii() or not value.isprintable() or " " in value:
        # Two lines pasted at once, or a masked copy. Refused here, because the
        # error it would cause further on quotes the key, and the window shows errors.
        return "That is not a key: copy only the text that starts with rk_."
    from reactor_sdk import fetch_jwt
    try:
        fetch_jwt(value, models=[model], max_sessions=1, expires_after=60)
    except Exception as error:
        return _plain(error)
    return ""


def _spent(model: str, seconds: float) -> str:
    return (f"{int(seconds // 60)} min {int(seconds % 60):02d} s, "
            f"about ${seconds * MODELS[model]['usd_per_s']:.2f}")


def _photo(path: str) -> bytes:
    """The face photo as it is sent: upright (Vidu ignores a phone's rotation
    tag, which the reader here applies), a JPEG of modest size whatever the
    file was, and without the file's name or what a camera embeds in it."""
    picture = imread_unicode(path)
    if picture is None:
        raise ValueError("the face photo could not be read")
    scale = PHOTO_SIDE / max(picture.shape[:2])
    if scale < 1:
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    done, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not done:
        raise ValueError("the face photo could not be read")
    return data.tobytes()


def _said(*sources: Any) -> str:
    """Reactor's own sentence for a refusal, else its code."""
    for field in ("reason", "message", "code"):
        for source in sources:
            if isinstance(source, dict) and source.get(field):
                return str(source[field]).rstrip(".")
    return ""


async def _start(reactor: Any, model: str, photo: bytes) -> None:
    reference = await reactor.upload_file(photo, name="face.jpg", mime_type="image/jpeg")
    if model == "reactor/vidu-s2-editing":
        await reactor.send_command(
            "start_edit", {"reference_image": reference, "editing_type": "subject_replacement"})
    else:
        await reactor.send_command("set_reference_image", {"reference_image": reference})
        await reactor.send_command("set_prompt", {"prompt": PROMPT})


async def live(model: str, api_key: str, photo: str, frames: "queue.Queue", show: Callable,
               stop: Any, say: Callable, minutes: int) -> None:
    """One paid session: camera frames from ``frames`` (BGR, with their camera
    time) go to the model, and its pictures go to ``show`` (BGR), until
    ``stop`` is set, ``minutes`` have passed or the model ends it. ``say``
    gets a line for the window now and then."""
    ending: list = []  # not empty once the session is ending
    session = asyncio.ensure_future(
        _session(model, api_key, photo, frames, show, stop, say, minutes, ending))
    told = False
    while not session.done():
        if stop.is_set() and not told and not ending:
            # Out of whatever it waits for (Reactor can take a while to find a free
            # machine) and into its finally. Once, and not when it is there already:
            # that would cut the disconnect short, which is the call that stops the cost.
            session.cancel()
            told = True
        await asyncio.sleep(0.05)
    try:
        await session
    except asyncio.CancelledError:
        pass


async def _session(model: str, api_key: str, photo: str, frames: "queue.Queue", show: Callable,
                   stop: Any, say: Callable, minutes: int, ending: list) -> None:
    from reactor_sdk import Reactor
    limit = minutes * 60
    reactor = Reactor(model, api_key, max_session_duration_seconds=limit)
    heard = {"failed": "", "again": False, "live": False}

    def on_message(message: Any) -> None:
        if not isinstance(message, dict):
            return
        data = message.get("data")
        data = data if isinstance(data, dict) else message
        if message.get("type") == "command_error":
            heard["failed"] = _said(data) or "the model refused a command"
        elif message.get("type") == "session_state":  # Vidu
            phase, end, error = data.get("phase"), data.get("end_reason"), data.get("last_error")
            if phase == "live":
                heard["live"] = True
            elif phase == "failed":
                heard["failed"] = _said(error) or "the edit could not start"
            elif phase == "ended" and end == "max_duration":
                heard["again"] = True  # each edit has a time limit of its own: start the next
            elif phase == "ended" and end == "content_policy":
                heard["failed"] = ("Reactor stopped it for its content rules (the photo or the picture)"
                                   + (f": {_said(error)}" if _said(error) else ""))
            elif phase == "ended" and end != "ended_by_client":
                # Whatever else ended it: left alone, the session stays on and paid with nothing to show.
                heard["failed"] = _said(error) or f"the edit ended ({end})"

    reactor.on("message", on_message)
    reactor.on("error", lambda error: heard.update(failed=_plain(error).rstrip(".")))
    out = reactor.track("main_video")
    # RGB from the model; the app works in BGR.
    out.on_frame(lambda frame: show(np.ascontiguousarray(frame[:, :, ::-1])))

    say("Connecting to the cloud model. Waiting for a free machine costs nothing...")
    began = None
    why = "The cloud model is off."
    asked = time.monotonic()
    try:
        picture = _photo(photo)  # before anything is paid for
        # The trial's first seconds, before Reactor is paid: spend() may wait for them (up to about 6 s), and
        # on a thread of its own, not this loop, which a wait would stall. Once granted, the loop's spend()
        # below never waits.
        if not await asyncio.to_thread(licence.spend):
            why = licence.status()["message"]
            return
        await reactor.connect()
        began = told = time.monotonic()  # ready: billed from here, before any picture
        say(f"Connected: paid from now (about ${per_minute(model):.2f} a minute). The first picture follows...")
        camera = await reactor.publish_track(MODELS[model]["camera"])
        await _start(reactor, model, picture)
        say(f"The cloud model is on (about ${per_minute(model):.2f} a minute). Close the preview window to stop.")
        while not stop.is_set():
            now = time.monotonic()
            gone = heard["failed"] or reactor.status == "disconnected"
            # Reactor counts the same limit from a little earlier (from `asked` at the
            # soonest), so its own stop can come first and look like a lost connection.
            if now - began >= limit or (gone and now - asked >= limit - 5):
                why = f"Stopped after {minutes} minutes, the limit set under More options."
                break
            if not licence.spend():  # the trial is used up: ended as at the limit, in the finally below
                why = licence.status()["message"]
                break
            if heard["failed"]:
                why = f"The cloud model stopped: {heard['failed']}."
                break
            if gone:
                why = "The connection to the cloud model was lost."
                break
            if heard["again"]:
                await _start(reactor, model, picture)
                heard["again"] = False  # after it: news of the edit that ended may still arrive meanwhile
            if heard["live"]:
                heard["live"] = False
                try:
                    await out.resume()  # Vidu's own example does this whenever an edit goes live
                except Exception:
                    pass
            try:
                shot = frames.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.005)
                continue
            frame = shot[0] if isinstance(shot, tuple) else shot  # with its camera time, or bare
            camera.push_frame(np.ascontiguousarray(frame[:, :, ::-1]))
            if now - told >= SAY_COST_EVERY_S:
                told = now
                say(f"Cloud model on: {_spent(model, now - began)} so far. Close the preview window to stop.")
            await asyncio.sleep(0)  # lets the model's pictures and messages in
    except Exception as error:
        why = f"The cloud model could not run: {_plain(error)}"
    finally:
        ending.append(True)  # live() must not cancel from here on
        try:
            # Ends the session: this is what stops the cost.
            await asyncio.wait_for(reactor.disconnect(), END_WAIT_S)
        except Exception as error:
            why += (f" The session could not be ended cleanly ({_plain(error)}); Reactor ends it "
                    f"by itself within 30 seconds. Check {KEYS_PAGE}.")
        finally:
            try:
                reactor.close()  # also drops a connect that was still on its way
            except Exception:
                pass
        say(why + (f" That session: {_spent(model, time.monotonic() - began)}." if began is not None else ""))
