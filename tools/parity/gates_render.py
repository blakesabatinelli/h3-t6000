#!/usr/bin/env python3
"""
gates_render.py - run tools/h3_generate.py unchanged, but keep its working files.

h3_generate.py renders into a temporary directory and deletes it. The gate test needs what is in there
(final latents and the decoded frames), so this wrapper hands h3_generate a directory that stays:

    gates_render.py --keep DIR [any h3_generate.py arguments]

Everything else (stages, defaults, output MP4) is h3_generate.py's own behaviour.
"""
import contextlib
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # tools/

argv = sys.argv[1:]
keep = None
if "--keep" in argv:
    i = argv.index("--keep")
    if i + 1 >= len(argv):
        sys.exit("--keep needs a directory")
    keep = os.path.abspath(argv[i + 1])
    del argv[i:i + 2]

import h3_generate  # noqa: E402

if keep:
    os.makedirs(keep, exist_ok=True)

    class _KeepTemp:
        """Stands in for the tempfile module inside h3_generate only: its TemporaryDirectory is `keep` and is not removed."""

        def __getattr__(self, name):
            return getattr(tempfile, name)

        @staticmethod
        @contextlib.contextmanager
        def TemporaryDirectory(*_a, **_k):
            yield keep

    h3_generate.tempfile = _KeepTemp()

sys.argv = [os.path.join(os.path.dirname(HERE), "h3_generate.py")] + argv
h3_generate.main()
