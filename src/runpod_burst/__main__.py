"""Module entrypoint for `python3 -m runpod_burst`."""

import sys

from runpod_burst.cli import main

if __name__ == "__main__":
    sys.exit(main())
