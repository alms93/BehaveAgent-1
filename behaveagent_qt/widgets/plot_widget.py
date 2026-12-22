"""Matplotlib plots for the desktop application's dock panels."""

from contextlib import contextmanager

from matplotlib import style
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QVBoxLayout, QWidget


class PlotWidget(QWidget):
    """Display one analysis figure with a navigation toolbar."""

    plot_updated = pyqtSignal()

    def __init__(self, parent=None, title="Plot"):
        super().__init__(parent)
        self.title = title
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)

        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.figure.patch.set_facecolor("white")

    @contextmanager
    def _axes(self, *, title=None, legend=False, grid=True):
        """Apply the dock style only while drawing, leaving analysis plots unchanged."""
        theme = next(
            (name for name in ("seaborn-v0_8-darkgrid", "seaborn-darkgrid") if name in style.available),
            "default",
        )
        with style.context(theme):
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            yield ax
            ax.set_title(title or self.title)
            if legend:
                ax.legend()
            if grid:
                ax.grid(True, alpha=0.3)
            self.canvas.draw()
        self.plot_updated.emit()

    def clear(self):
        self.figure.clear()
        self.canvas.draw()

    def plot(self, x, y, label=None, color=None, linewidth=2, marker=None):
        with self._axes(legend=bool(label)) as ax:
            ax.plot(x, y, label=label, color=color, linewidth=linewidth, marker=marker)

    def scatter(self, x, y, label=None, color=None, s=20, alpha=0.6):
        with self._axes(legend=bool(label)) as ax:
            ax.scatter(x, y, label=label, c=color, s=s, alpha=alpha)

    def plot_multiple(self, data_dict, xlabel="X", ylabel="Y", title=None):
        with self._axes(title=title, legend=True) as ax:
            for label, (x, y) in data_dict.items():
                ax.plot(x, y, label=label, linewidth=2)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

    def plot_time_series(self, time, values, label="Value", xlabel="Time (s)", ylabel="Value"):
        with self._axes(legend=True) as ax:
            ax.plot(time, values, label=label, linewidth=2)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

    def plot_trajectory(self, x, y, label="Trajectory", color=None):
        with self._axes(legend=True) as ax:
            lines = ax.plot(x, y, label=label, color=color, linewidth=2, alpha=0.7)
            points = lines[0].get_xydata() if lines else []
            if len(points):
                ax.scatter(*points[0], color="green", s=100, marker="o", label="Start", zorder=5)
                ax.scatter(*points[-1], color="red", s=100, marker="s", label="End", zorder=5)
            ax.set_xlabel("X Position (pixels)")
            ax.set_ylabel("Y Position (pixels)")
            ax.set_aspect("equal", adjustable="box")

    def plot_heatmap(self, data, xlabel="X", ylabel="Y", title=None, cmap="viridis"):
        with self._axes(title=title, grid=False) as ax:
            image = ax.imshow(data, cmap=cmap, aspect="auto")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            self.figure.colorbar(image, ax=ax)

    def save_figure(self, filepath):
        self.figure.savefig(filepath, dpi=300, bbox_inches="tight", facecolor="white")

    def get_figure(self):
        return self.figure
