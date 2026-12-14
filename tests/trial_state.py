"""For the tests of the places that ask modules.licence: the module as after the
server's answer, with `seconds` of the trial left and nothing more on the server (0: the trial is over), or
offline. No request, no licence file and no thread: what would go on line is stood in for, and checked unused.

    with trial_state.trial(3) as now:   # now[0] is the licence's clock, which only the test moves
        ...
"""
import contextlib
import os
import tempfile
from unittest.mock import patch

import licensed  # noqa  (the path to the repository; tests/licensed.py stays in force outside the block)
from modules import licence


@contextlib.contextmanager
def trial(seconds: float = 0.0, offline: str = ""):
    now, asked = [1000.0], []

    def no_network(url, body):
        asked.append(url)
        raise OSError("no network in the tests")

    with tempfile.TemporaryDirectory() as folder, \
            patch.object(licence, "FILE", os.path.join(folder, "faceswapper", "licence.json")), \
            patch.object(licence, "_http", no_network), patch.object(licence, "_clock", lambda: now[0]), \
            patch.object(licence, "device", lambda: "0" * 64), patch.object(licence._State, "licensed", False):
        licence._reset()
        s = licence._s
        s.started = s.looked = s.answered = True
        s.got = True  # as after a chunk granted earlier in this run: spend() never waits here
        s.granted, s.left, s.failed = float(seconds), 0, offline
        try:
            yield now
        finally:
            licence._reset()
    assert not asked, asked
