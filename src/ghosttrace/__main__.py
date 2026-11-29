"""Entrypoint for ``python -m ghosttrace``."""

from __future__ import annotations

import sys

from ghosttrace.cli import main

if __name__ == "__main__":
    sys.exit(main())
