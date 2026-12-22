"""Figure helpers, silhouette features and coordinate filters."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.analysis_sdk import AnalysisSDK, make_repl_globals
from core.coordinate_filters import (
    apply_coordinate_filters_to_array,
    apply_filters_to_tracking_dataset,
    save_filtered_tracking_dataset,
)
from tools.interactive.silhouette_features import compute_video_silhouette_features

# Figure helpers
# REPL figure helpers, frame coordinates and publication of rendered files.


def _write_tiny_video(path, *, width=80, height=64, frames=6):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    for index in range(frames):
        frame = np.full((height, width, 3), 40 + index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return str(path)


def _png_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def test_keypoints_on_frame_saves_labeled_overlay(tmp_path):
    video = _write_tiny_video(tmp_path / "clip.mp4")
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})

    out = sdk.keypoints_on_frame(
        video,
        {"nose": (10.0, 12.0), "tail_base": (60.0, 50.0), "bad": (np.nan, 5.0)},
        tmp_path / "figs" / "keypoints.png",
        frame_index=2,
        polygons=[(5, 5), (75, 5), (75, 59), (5, 59)],
        title="example",
    )

    data = _png_bytes(out)
    assert data.startswith(b"\x89PNG")
    assert len(data) > 2_000


def test_trajectory_on_frame_drops_nans_and_subsamples(tmp_path):
    video = _write_tiny_video(tmp_path / "clip.mp4")
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    xy = np.column_stack(
        [
            np.linspace(5, 75, 9000),
            np.linspace(5, 59, 9000),
        ]
    ).astype(np.float32)
    xy[100:200] = np.nan

    out = sdk.trajectory_on_frame(
        video,
        xy,
        tmp_path / "trajectory.png",
        max_points=500,
    )

    assert _png_bytes(out).startswith(b"\x89PNG")


def test_trajectory_on_frame_preserves_missing_sample_gaps(tmp_path, monkeypatch):
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    plotted_segments = []

    class FakeAxes:
        def plot(self, x, y, **kwargs):
            plotted_segments.append(np.column_stack([x, y]))

        def scatter(self, *args, **kwargs):
            return object()

    class FakeFigure:
        def colorbar(self, *args, **kwargs):
            return None

    def fake_save(video, frame_index, out_path, title, draw, polygons=None):
        draw(FakeAxes(), FakeFigure(), np.zeros((8, 8, 3), dtype=np.uint8))
        return str(out_path)

    monkeypatch.setattr(sdk, "_save_frame_figure", fake_save)
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [np.nan, np.nan],
            [50.0, 50.0],
            [51.0, 51.0],
            [-1.0, -1.0],
            [70.0, 70.0],
        ]
    )

    sdk.trajectory_on_frame("video.mp4", xy, tmp_path / "unused.png")

    assert len(plotted_segments) == 3
    np.testing.assert_array_equal(plotted_segments[0], xy[:2])
    np.testing.assert_array_equal(plotted_segments[1], xy[3:5])
    np.testing.assert_array_equal(plotted_segments[2], xy[6:7])


def test_occupancy_heatmap_on_frame_with_geometry_dict_polygon(tmp_path):
    video = _write_tiny_video(tmp_path / "clip.mp4")
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    rng_xy = np.column_stack(
        [
            20 + 40 * np.abs(np.sin(np.linspace(0, 20, 3000))),
            10 + 40 * np.abs(np.cos(np.linspace(0, 17, 3000))),
        ]
    )

    out = sdk.occupancy_heatmap_on_frame(
        video,
        rng_xy,
        tmp_path / "occupancy.png",
        polygons={"points_px": {"tl": [5, 5], "tr": [75, 5], "br": [75, 59], "bl": [5, 59]}},
    )

    assert _png_bytes(out).startswith(b"\x89PNG")


def test_figure_helpers_are_exposed_in_repl_globals():
    repl_globals = make_repl_globals({"experiment_root": "/tmp"})

    for name in ("keypoints_on_frame", "trajectory_on_frame", "occupancy_heatmap_on_frame"):
        assert callable(repl_globals[name])


def test_group_strip_plot_saves_png(tmp_path):
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})

    out = sdk.group_strip_plot(
        {"A": [1.0, 2.0, np.nan], "B": [2.5, 3.5, 4.0], "C": [1.5]},
        tmp_path / "figs" / "strip.png",
        ylabel="path rate (aw/min)",
        title="example",
    )

    data = _png_bytes(out)
    assert data.startswith(b"\x89PNG")
    assert len(data) > 2_000


def test_effect_ci_plot_accepts_low_high_and_ci_forms(tmp_path):
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})

    out = sdk.effect_ci_plot(
        [
            {"label": "B-C path", "effect": 1.6, "low": 0.1, "high": 3.0},
            {"label": "B-C turning", "effect": 495.0, "ci": (32.0, 941.0)},
        ],
        tmp_path / "forest.png",
        xlabel="effect",
    )

    assert _png_bytes(out).startswith(b"\x89PNG")


def test_result_figure_helpers_are_exposed_in_repl_globals():
    repl_globals = make_repl_globals({"experiment_root": "/tmp"})

    for name in ("group_strip_plot", "effect_ci_plot"):
        assert callable(repl_globals[name])


@pytest.mark.parametrize("overlay", [True, False])
def test_no_extension_returns_the_rendered_filename(tmp_path, overlay):
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    target = tmp_path / "figure"
    if overlay:
        video = _write_tiny_video(tmp_path / "clip.mp4")
        path = sdk.keypoints_on_frame(video, {"center": (8, 9)}, target)
    else:
        path = sdk.group_strip_plot({"trial": [1.0, 2.0]}, target)
    assert Path(path) == target.with_suffix(".png")
    assert _png_bytes(path).startswith(b"\x89PNG")


def test_interrupted_render_preserves_the_previous_figure(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    output = tmp_path / "final.png"
    output.write_bytes(b"previous")

    def fail(self, destination, **kwargs):
        Path(destination).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(OSError, match="disk full"):
        sdk.group_strip_plot({"trial": [1.0, 2.0]}, output)
    assert output.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [output]


def test_frame_keypoints_omit_missing_labels_and_sentinel_values(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    labels = []
    monkeypatch.setattr(Axes, "annotate", lambda self, label, *args, **kwargs: labels.append(label))
    video = _write_tiny_video(tmp_path / "clip.mp4")
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    sdk.keypoints_on_frame(
        video, {"observed": (5, 10), "missing": (-1, -1), "incomplete": [5]}, tmp_path / "points.png"
    )
    assert labels == ["observed"]


# Silhouette features
# Cached silhouette features on a synthetic top-view video.


def _video(path, n=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 120))
    centres = []
    for i in range(n):
        frame = np.full((120, 320, 3), 200, np.uint8)
        cx, cy = 40 + 8 * i, 60  # moves far enough that the median background is empty
        cv2.ellipse(frame, (cx, cy), (16, 7), 0, 0, 360, (30, 30, 30), -1)
        writer.write(frame)
        centres.append((cx, cy))
    writer.release()
    return centres


def test_silhouette_features_track_the_blob_and_cache(tmp_path):
    video = tmp_path / "mouse.avi"
    centres = _video(video)
    df = compute_video_silhouette_features(
        str(video), stride=2, cache_dir=tmp_path / "cache", background_samples=30
    )
    assert len(df) == 15 and df["valid"].all()
    err = np.hypot(
        df["cx"] - [centres[i][0] for i in df["frame_index"]],
        df["cy"] - [centres[i][1] for i in df["frame_index"]],
    )
    assert float(err.max()) < 2.0
    assert 1.8 < float(df["elongation"].median()) < 2.8
    again = compute_video_silhouette_features(
        str(video), stride=2, cache_dir=tmp_path / "cache", background_samples=30
    )
    assert again.attrs.get("cached") and np.allclose(again["cx"], df["cx"])


def test_arena_polygon_excludes_blobs_outside(tmp_path):
    video = tmp_path / "mouse.avi"
    _video(video)
    df = compute_video_silhouette_features(
        str(video),
        stride=5,
        arena_polygon=[[0, 0], [20, 0], [20, 20], [0, 20]],
        arena_widen=0.0,
        background_samples=30,
    )
    assert not df["valid"].any()


# Coordinate filters


def test_coordinate_filter_smooths_without_changing_shape():
    coords = np.array(
        [
            [[0.0, 0.0]],
            [[1.0, 1.0]],
            [[100.0, 100.0]],
            [[3.0, 3.0]],
            [[4.0, 4.0]],
        ],
        dtype=float,
    )

    result = apply_coordinate_filters_to_array(
        coords,
        ["body_center"],
        filters={"median": True},
        parameters={"median": {"window_size": 3}},
    )

    assert result["coords_3d"].shape == coords.shape
    assert result["coords_3d"][2, 0, 0] == 3.0
    assert result["filters_applied"] == ["median"]
    assert result["summary"]["per_label"]["body_center"]["raw_valid_fraction"] == 1.0


def test_outlier_filter_can_target_exact_labels_without_altering_other_entities():
    coords = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[300.0, 300.0], [300.0, 300.0]],
            [[2.0, 2.0], [600.0, 600.0]],
            [[3.0, 3.0], [900.0, 900.0]],
            [[4.0, 4.0], [1200.0, 1200.0]],
            [[5.0, 5.0], [1500.0, 1500.0]],
        ],
        dtype=float,
    )

    result = apply_coordinate_filters_to_array(
        coords,
        ["mouse_position", "robot_position"],
        filters={"outlier": True, "median": False},
        parameters={
            "outlier": {
                "threshold_mad": 8.0,
                "min_abs_step_px": 100.0,
                "include_labels": ["mouse_position"],
            }
        },
    )

    assert not np.isfinite(result["coords_3d"][1, 0]).all()
    np.testing.assert_array_equal(result["coords_3d"][:, 1], coords[:, 1])
    assert result["parameters"]["outlier"]["include_labels"] == ["mouse_position"]


def test_outlier_filter_rejects_unknown_label_scope():
    with np.testing.assert_raises_regex(ValueError, "Unknown include_labels"):
        apply_coordinate_filters_to_array(
            np.zeros((6, 1, 2), dtype=float),
            ["body_center"],
            filters={"outlier": True, "median": False},
            parameters={"outlier": {"include_labels": ["nose"]}},
        )


@pytest.mark.parametrize("custom_name", [None, "tracked", "tracked.custom"])
def test_save_filtered_dataset_updates_metadata_for_future_sdk_discovery(tmp_path, custom_name):
    ltm_dir = tmp_path / "long_term_memory"
    coord_dir = ltm_dir / "coordinates" / "Video_A"
    coord_dir.mkdir(parents=True)
    tracking_id = "Video_A_body_center"
    raw_path = coord_dir / f"{tracking_id}_raw.npy"
    np.save(
        raw_path,
        np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [30.0, 30.0],
                [3.0, 3.0],
                [4.0, 4.0],
            ],
            dtype=float,
        ),
    )
    metadata_path = coord_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "datasets": {
                    tracking_id: {
                        "id": tracking_id,
                        "video_base": "Video_A",
                        "labels": ["body_center"],
                        "n_frames": 5,
                        "fps": 25.0,
                        "duration_seconds": 0.2,
                        "coordinate_paths": {"raw": str(raw_path)},
                        "metadata_path": str(metadata_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    analysis_data = {"long_term_memory_dir": str(ltm_dir)}
    sdk = AnalysisSDK(analysis_data)
    dataset = sdk.load_tracking_dataset(coordinate_key="raw")

    result = apply_filters_to_tracking_dataset(
        dataset,
        filters={"median": True},
        parameters={"median": {"window_size": 3}},
    )
    destination = str(tmp_path / custom_name) if custom_name else None
    saved = save_filtered_tracking_dataset(result, output_path=destination, save_json_records=True)

    assert saved["metadata_updated"] is True
    assert saved["filtered_path"].endswith(f"{custom_name}.npy" if custom_name else "_filtered.npy")
    assert Path(saved["records_path"]).is_file()
    summary = json.loads(Path(saved["summary_path"]).read_text(encoding="utf-8"))
    assert summary["filtered_path"] == saved["filtered_path"]

    refreshed = AnalysisSDK(analysis_data)
    datasets = refreshed.list_tracking_datasets()
    keys = {item["coordinate_key"] for item in datasets}
    default = refreshed.load_tracking_dataset()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    coordinate_paths = metadata["datasets"][tracking_id]["coordinate_paths"]

    assert "raw" in keys
    assert "filtered" in keys
    assert "active" not in keys
    assert "active" not in coordinate_paths
    assert default["path"] == saved["filtered_path"]
    assert default["coords_flat"][2, 0] == 3.0


def test_filter_helper_accepts_canonical_tracking_dataset_dict(tmp_path):
    raw_path = tmp_path / "Video_A_body_center_raw.npy"
    np.save(raw_path, np.array([[0.0, 0.0], [20.0, 20.0], [2.0, 2.0]], dtype=float))

    result = apply_filters_to_tracking_dataset(
        {
            "video_name": "Video_A.mp4",
            "labels": ["body_center"],
            "coordinate_paths": {"raw": str(raw_path)},
        },
        filters={"median": True},
        parameters={"median": {"window_size": 3}},
    )

    assert result.source_path == str(raw_path)
    assert result.filtered_coords_flat.shape == (3, 2)
    assert result.summary["n_features"] == 1
