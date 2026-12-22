"""Shared setup for the whole suite.

Qt runs without a display, and web views can be created whatever test runs first.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtCore import QCoreApplication, Qt
except ImportError:
    pass
else:
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
