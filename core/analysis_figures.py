"""Render experiment overlays and result figures for the analysis SDK."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from core.file_store import atomic_output_path


class AnalysisFiguresMixin:
    @classmethod
    def _figure_polygons(cls, polygons: Any) -> list[np.ndarray]:
        if polygons is None:
            return []
        if isinstance(polygons, dict):
            candidate = polygons.get("points_px", polygons)
            values = list(candidate.values()) if isinstance(candidate, dict) else candidate
            return cls._figure_polygons([values])
        arr = np.asarray(polygons, dtype=object)
        try:
            single = np.asarray(polygons, dtype=np.float32)
            if single.ndim == 2 and single.shape[1] == 2:
                return [single]
        except (TypeError, ValueError):
            pass
        out: list[np.ndarray] = []
        for item in list(arr):
            out.extend(cls._figure_polygons(item))
        return out

    def _save_frame_figure(self, video, frame_index, out_path, title, draw, polygons=None) -> str:
        import matplotlib.pyplot as plt

        frame = self.load_video_frame(video, frame_index)["frame"]
        height, width = frame.shape[:2]
        fig, ax = plt.subplots(figsize=(9.0, max(3.0, 9.0 * height / max(width, 1))))
        try:
            ax.imshow(frame)
            draw(ax, fig, frame)
            for polygon in self._figure_polygons(polygons):
                closed = np.vstack([polygon, polygon[:1]])
                ax.plot(closed[:, 0], closed[:, 1], color="yellow", lw=2)
            ax.set_xlim(0, width)
            ax.set_ylim(height, 0)
            ax.axis("off")
            if title:
                ax.set_title(str(title), fontsize=10)
            return self._save_result_figure(fig, out_path)
        finally:
            plt.close(fig)

    def keypoints_on_frame(
        self,
        video: Any,
        points: Any,
        out_path: str | os.PathLike,
        *,
        frame_index: int = 0,
        polygons: Any = None,
        title: str | None = None,
    ) -> str:
        """Save one video frame with labeled keypoints drawn on it; returns the PNG path.

        ``points``: dict label -> (x, y), or a sequence of (x, y). ``polygons``
        (optional): one or more ordered pixel outlines (e.g. arena corners or a
        zone boundary) drawn in yellow.
        """
        if isinstance(points, dict):
            items = [(str(label), value) for label, value in points.items()]
        else:
            items = [
                (f"p{index + 1}", value)
                for index, value in enumerate(np.asarray(points, dtype=np.float32).reshape(-1, 2))
            ]

        def draw(ax, fig, frame):
            import matplotlib.pyplot as plt

            colors = plt.get_cmap("tab10")
            for index, (label, value) in enumerate(items):
                xy = np.asarray(value, dtype=np.float32).reshape(-1)[:2]
                if xy.size != 2 or not np.isfinite(xy).all() or np.all(xy == -1):
                    continue
                color = colors(index % 10)
                ax.scatter(xy[0], xy[1], s=70, color=color, edgecolors="black", zorder=5)
                ax.annotate(
                    label,
                    (xy[0], xy[1]),
                    xytext=(6, -6),
                    textcoords="offset points",
                    fontsize=8,
                    color="white",
                    bbox={"facecolor": color, "alpha": 0.8, "pad": 1.2, "edgecolor": "none"},
                )

        return self._save_frame_figure(video, frame_index, out_path, title, draw, polygons)

    def trajectory_on_frame(
        self,
        video: Any,
        xy: Any,
        out_path: str | os.PathLike,
        *,
        frame_index: int = 0,
        polygons: Any = None,
        max_points: int = 4000,
        title: str | None = None,
    ) -> str:
        """Save a trajectory (Nx2 pixel coordinates) over a video frame; returns the PNG path.

        Non-finite and ``(-1, -1)`` sentinel rows break the rendered path rather
        than being connected across missing observations. Long tracks are
        evenly subsampled within each continuous segment; points are colored by
        their original frame order.
        """
        track = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
        valid = np.isfinite(track).all(axis=1) & ~np.all(track == -1, axis=1)
        boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(np.int8)))
        segments = [
            (np.arange(start, stop, dtype=int), track[start:stop])
            for start, stop in boundaries.reshape(-1, 2)
        ]
        total_valid = int(np.sum(valid))
        stride = max(1, int(np.ceil(total_valid / max(int(max_points), 2))))
        sampled_segments: list[tuple[np.ndarray, np.ndarray]] = []
        for frame_indices, values in segments:
            keep = np.arange(0, len(values), stride, dtype=int)
            if len(values) and (not len(keep) or keep[-1] != len(values) - 1):
                keep = np.r_[keep, len(values) - 1]
            sampled_segments.append((frame_indices[keep], values[keep]))

        def draw(ax, fig, frame):
            if not sampled_segments:
                return
            for _, values in sampled_segments:
                ax.plot(values[:, 0], values[:, 1], color="deepskyblue", lw=0.7, alpha=0.5)
            frame_indices = np.concatenate([item[0] for item in sampled_segments])
            values = np.concatenate([item[1] for item in sampled_segments], axis=0)
            scatter = ax.scatter(
                values[:, 0],
                values[:, 1],
                c=frame_indices,
                cmap="viridis",
                s=3,
            )
            fig.colorbar(scatter, ax=ax, fraction=0.035, label="frame index")

        return self._save_frame_figure(video, frame_index, out_path, title, draw, polygons)

    def occupancy_heatmap_on_frame(
        self,
        video: Any,
        xy: Any,
        out_path: str | os.PathLike,
        *,
        frame_index: int = 0,
        bins: int = 48,
        polygons: Any = None,
        title: str | None = None,
    ) -> str:
        """Save an occupancy heatmap (Nx2 pixel coordinates) over a video frame."""
        track = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
        track = track[np.isfinite(track).all(axis=1) & ~np.all(track == -1, axis=1)]

        def draw(ax, fig, frame):
            if not len(track):
                return
            height, width = frame.shape[:2]
            counts, _x_edges, _y_edges = np.histogram2d(
                track[:, 0],
                track[:, 1],
                bins=int(bins),
                range=[[0, width], [0, height]],
            )
            masked = np.ma.masked_where(counts.T <= 0, counts.T)
            image = ax.imshow(
                masked,
                extent=(0, width, height, 0),
                cmap="magma",
                alpha=0.65,
                zorder=3,
            )
            fig.colorbar(image, ax=ax, fraction=0.035, label="frames per bin")

        return self._save_frame_figure(video, frame_index, out_path, title, draw, polygons)

    @staticmethod
    def _save_result_figure(fig, out_path: str | os.PathLike) -> str:
        destination = Path(out_path).expanduser()
        if not destination.suffix:
            extension = fig.canvas.get_default_filetype()
            destination = Path(f"{str(destination).rstrip('.')}.{extension}")
        with atomic_output_path(destination) as temporary:
            fig.savefig(temporary, dpi=130, bbox_inches="tight")
        return str(destination.resolve())

    def group_strip_plot(
        self,
        values_by_group: Mapping[str, Any],
        out_path: str | os.PathLike,
        *,
        ylabel: str | None = None,
        title: str | None = None,
        colors: Mapping[str, Any] | None = None,
    ) -> str:
        """Save a per-group strip plot (individual points + group medians); returns the PNG path.

        ``values_by_group``: dict group label -> numeric values, one point per
        experimental unit (e.g. per animal). Non-finite values are dropped.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        try:
            jitter = np.random.default_rng(0)
            palette = plt.get_cmap("tab10")
            for index, (label, values) in enumerate(values_by_group.items()):
                arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
                arr = arr[np.isfinite(arr)]
                color = (colors or {}).get(label) if colors else palette(index % 10)
                xs = index + jitter.uniform(-0.16, 0.16, len(arr))
                ax.plot(xs, arr, "o", ms=4, color=color, mec="black", mew=0.3, alpha=0.85)
                if len(arr):
                    median = float(np.median(arr))
                    ax.plot([index - 0.27, index + 0.27], [median, median], color="black", lw=1.3)
            ax.set_xticks(range(len(values_by_group)))
            ax.set_xticklabels([str(label) for label in values_by_group])
            if ylabel:
                ax.set_ylabel(str(ylabel))
            if title:
                ax.set_title(str(title), fontsize=10)
            return self._save_result_figure(fig, out_path)
        finally:
            plt.close(fig)

    def effect_ci_plot(
        self,
        effects: Any,
        out_path: str | os.PathLike,
        *,
        xlabel: str | None = None,
        title: str | None = None,
        reference: float = 0.0,
    ) -> str:
        """Save a forest plot of effect sizes with confidence intervals; returns the PNG path.

        ``effects``: sequence of dicts with ``label``, ``effect``, and either
        ``low``/``high`` or ``ci`` as a (low, high) pair. A dashed vertical line
        marks ``reference`` (default 0, the null).
        """
        import matplotlib.pyplot as plt

        entries = []
        for item in effects:
            low, high = (
                item.get("ci")
                if isinstance(item.get("ci"), (list, tuple))
                else (item.get("low"), item.get("high"))
            )
            entries.append(
                (
                    str(item.get("label", f"effect {len(entries) + 1}")),
                    float(item["effect"]),
                    float(low),
                    float(high),
                )
            )
        fig, ax = plt.subplots(figsize=(3.6, 0.5 + 0.42 * max(len(entries), 1)))
        try:
            for row, (_, effect, low, high) in enumerate(reversed(entries)):
                ax.errorbar(
                    effect,
                    row,
                    xerr=[[effect - low], [high - effect]],
                    fmt="o",
                    ms=4.5,
                    capsize=3,
                    color="#31456F",
                    lw=1.2,
                )
            ax.axvline(float(reference), color="#888888", lw=0.9, ls="--")
            ax.set_yticks(range(len(entries)))
            ax.set_yticklabels([label for label, *_ in reversed(entries)])
            ax.set_ylim(-0.6, max(len(entries), 1) - 0.4)
            if xlabel:
                ax.set_xlabel(str(xlabel))
            if title:
                ax.set_title(str(title), fontsize=10)
            return self._save_result_figure(fig, out_path)
        finally:
            plt.close(fig)
