"""Entrypoint when running `python -m vg`."""
from __future__ import annotations

import sys
from vg.main import main

if __name__ == "__main__":
    sys.exit(main())
