"""Allow ``python -m sattransit`` to launch the GUI."""

import sys

from sattransit.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
