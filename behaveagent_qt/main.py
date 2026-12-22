"""
BehaveAgent PyQt6 Application Entry Point
"""

import sys
from pathlib import Path

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from behaveagent_qt.main_window import MainWindow
from behaveagent_qt.utils.settings import Settings


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName("BehaveAgent")
    app.setApplicationDisplayName("BehaveAgent")
    app.setDesktopFileName("behaveagent")
    app.setOrganizationName("BehaveAgent")
    app.setStyleSheet("""
        QSlider::groove:horizontal {
            border: none;
            height: 4px;
            background: #dbeafe;
            border-radius: 2px;
            margin: 0 8px;
        }
        QSlider::sub-page:horizontal {
            background: #60a5fa;
            border-radius: 2px;
        }
        QSlider::add-page:horizontal {
            background: #e5e7eb;
            border-radius: 2px;
        }
        QSlider::handle:horizontal {
            background: #38bdf8;
            border: 2px solid white;
            width: 14px;
            height: 14px;
            margin: -5px -7px;
            border-radius: 7px;
        }
        QSlider::handle:horizontal:hover {
            background: #0ea5e9;
        }
        QSlider::groove:vertical {
            border: none;
            width: 4px;
            background: #dbeafe;
            border-radius: 2px;
            margin: 8px 0;
        }
        QSlider::sub-page:vertical {
            background: #e5e7eb;
            border-radius: 2px;
        }
        QSlider::add-page:vertical {
            background: #60a5fa;
            border-radius: 2px;
        }
        QSlider::handle:vertical {
            background: #38bdf8;
            border: 2px solid white;
            width: 14px;
            height: 14px;
            margin: -7px -5px;
            border-radius: 7px;
        }
        QSlider::handle:vertical:hover {
            background: #0ea5e9;
        }
        QScrollBar:vertical {
            background: transparent;
            width: 10px;
            margin: 0;
            border: none;
        }
        QScrollBar::handle:vertical {
            background: #93c5fd;
            border: none;
            min-height: 34px;
            border-radius: 4px;
            margin: 1px;
        }
        QScrollBar::handle:vertical:hover {
            background: #60a5fa;
        }
        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical {
            height: 0;
            border: none;
            background: transparent;
        }
        QScrollBar::add-page:vertical,
        QScrollBar::sub-page:vertical {
            background: transparent;
        }
        QScrollBar:horizontal {
            background: transparent;
            height: 10px;
            margin: 0;
            border: none;
        }
        QScrollBar::handle:horizontal {
            background: #93c5fd;
            border: none;
            min-width: 34px;
            border-radius: 4px;
            margin: 1px;
        }
        QScrollBar::handle:horizontal:hover {
            background: #60a5fa;
        }
        QScrollBar::add-line:horizontal,
        QScrollBar::sub-line:horizontal {
            width: 0;
            border: none;
            background: transparent;
        }
        QScrollBar::add-page:horizontal,
        QScrollBar::sub-page:horizontal {
            background: transparent;
        }
    """)

    icon_path = Path(__file__).parent.parent / "themes" / "logo_r.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    settings = Settings()

    window = MainWindow(settings)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
