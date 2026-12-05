"""PyQt5 GUI for sattransit (see :mod:`sattransit.gui.app` for the entry point)."""

import os


def _sanitize_qt_plugin_paths() -> None:
    """Remove plugin paths inherited from cv2's bundled Qt.

    Importing ``cv2`` (opencv-python ships a private Qt build) exports
    ``QT_QPA_PLATFORM_PLUGIN_PATH`` pointing into ``cv2/qt/plugins``.  When
    PyQt5 then creates its ``QApplication``, Qt tries to load the platform
    plugin (e.g. ``xcb``) from that directory -- a plugin built against a
    *different* Qt library -- and aborts with::

        QObject::moveToThread: Current thread ... is not the object's thread
        Could not load the Qt platform plugin "xcb" in ".../cv2/qt/plugins"

    Deleting the variable restores PyQt5's own plugin directory.  This runs
    at GUI-package import time, so it always happens before any QApplication
    exists, no matter which module imported cv2 first.  Only paths that
    actually point into cv2 are removed; user-set plugin paths are kept.
    """
    for var in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH"):
        value = os.environ.get(var)
        if value and "cv2" in value:
            del os.environ[var]


_sanitize_qt_plugin_paths()
