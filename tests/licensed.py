"""Imported by every test (and child script) that swaps, starts a worker, a file job or the engine:
`import licensed  # noqa`. The licence module then says "licensed" with no request, no file and no thread.

It sets the default of the module's state class rather than the current state: licence._reset() builds a fresh
state from that class, so a test that resets the module still runs as on a licensed computer.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import licence  # noqa: E402

licence._State.licensed = True
