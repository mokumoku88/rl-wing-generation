"""Test-wide setup (e.g. matplotlib config dir for CI / sandbox)."""

import os
import tempfile

# Avoid writing to ~/.matplotlib when the home directory is not writable.
_tmp = tempfile.mkdtemp(prefix="mpl_")
os.environ.setdefault("MPLCONFIGDIR", _tmp)
