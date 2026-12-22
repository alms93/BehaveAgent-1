"""Helpers available to analysis code."""

import json

import cv2
import numpy as np
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from core.analysis_sdk import AnalysisSDK, build_artifact_registry, make_repl_globals
from core.mask_store import save_mask_h5d, save_rigid_mask_track_h5d
from core.message_utils import clean_orphan_tool_messages, prepare_messages_for_context
from core.state_utils import compact_analysis_data_inplace
from tools.registry import (
    _classify_repl_error,
    _compact_repl_error,
    _compact_repl_success,
    _extract_stdout_facts,
    _write_repl_log,
)

REMOVED_PUBLIC_TRACKING_KEYS = {
    "dataset_id",
    "dataset_key",
    "coordinate_file",
    "coordinate_files",
    "metadata_file",
    "label_order",
    "features",
    "metrics_files",
    "filtered_coordinates",
}


TRACKING_DATASET_ENTRY_KEYS = {
    "id",
    "video_name",
    "video_path",
    "coordinate_key",
    "path",
    "raw_path",
    "filtered_path",
    "shape",
    "labels",
    "fps",
    "metadata_path",
    "confidence_path",
    "filter_summary_path",
    "filter_source_path",
    "filters_applied",
    "filter_parameters",
    "lineage",
    "is_accepted",
}


LOADED_TRACKING_DATASET_KEYS = {
    "id",
    "coordinate_key",
    "path",
    "coordinate_paths",
    "coords_flat",
    "coords_3d",
    "confidence",
    "confidence_path",
    "label_indices",
    "labels",
    "fps",
    "video_name",
    "video_path",
    "metadata_path",
    "metadata",
    "filter_summary_path",
    "filters_applied",
    "filter_parameters",
    "accepted_tracking_dataset",
}


def _two_raw_tracks(tmp_path):
    tracks = {}
    for value, key in enumerate(("nose", "tail"), 1):
        path = tmp_path / f"{key}.npy"
        np.save(path, np.full((3, 2), value, dtype=np.float32))
        tracks[key] = {
            "video_name": "sample.mp4",
            "labels": [key],
            "coordinate_paths": {"raw": str(path)},
        }
    return tracks


def test_tracking_ids_resolve_each_dataset_across_order_changes(tmp_path):
    tracks = _two_raw_tracks(tmp_path)
    data = {"experiment_root": str(tmp_path), "tracking_state": {"tracking_results": tracks}}
    sdk = AnalysisSDK(data)
    entries = sdk.list_tracking_datasets()
    ids = {entry["labels"][0]: entry["id"] for entry in entries}
    assert len(set(ids.values())) == 2
    with pytest.raises(ValueError, match=r"ambiguous|Multiple"):
        sdk.load_tracking_dataset()
    with pytest.raises(ValueError, match="ambiguous"):
        sdk.accept_tracking_dataset(video="sample.mp4", coordinate_key="raw")
    sdk.accept_tracking_dataset(ids["tail"])
    fresh = AnalysisSDK(
        {
            "experiment_root": str(tmp_path),
            "tracking_state": {"tracking_results": dict(reversed(tracks.items()))},
        }
    )
    for label, value in (("nose", 1), ("tail", 2)):
        loaded = fresh.load_tracking_dataset(ids[label])
        assert loaded["labels"] == [label]
        np.testing.assert_equal(loaded["coords_flat"], value)
    assert fresh.load_tracking_dataset()["id"] == ids["tail"]


def test_existing_acceptance_keeps_its_id_when_a_sibling_appears(tmp_path):
    tracks = _two_raw_tracks(tmp_path)
    initial = {
        "experiment_root": str(tmp_path),
        "tracking_state": {"tracking_results": {"tail": tracks["tail"]}},
    }
    original = AnalysisSDK(initial).accept_tracking_dataset()
    assert original["accepted_tracking_dataset_id"] == "tracking_coordinates:sample.mp4:raw"
    refreshed = AnalysisSDK(
        {"experiment_root": str(tmp_path), "tracking_state": {"tracking_results": tracks}}
    )
    loaded = refreshed.load_tracking_dataset()
    assert loaded["id"] == original["accepted_tracking_dataset_id"]
    assert loaded["labels"] == ["tail"]
    assert [entry["labels"] for entry in refreshed.list_tracking_datasets() if entry["is_accepted"]] == [
        ["tail"]
    ]


def test_absent_accepted_track_cannot_select_an_unrelated_file(tmp_path):
    tracks = _two_raw_tracks(tmp_path)
    root = str(tmp_path)
    initial = AnalysisSDK(
        {"experiment_root": root, "tracking_state": {"tracking_results": {"tail": tracks["tail"]}}}
    )
    initial.accept_tracking_dataset()
    fresh = AnalysisSDK(
        {"experiment_root": root, "tracking_state": {"tracking_results": {"nose": tracks["nose"]}}}
    )
    assert not fresh.list_tracking_datasets()[0]["is_accepted"]
    with pytest.raises(KeyError):
        fresh.load_tracking_dataset("tracking_coordinates:sample.mp4:raw")
    with pytest.raises(KeyError):
        fresh.resolve_artifact("tracking_coordinates:sample.mp4:raw")
    with pytest.raises(KeyError, match="Accepted tracking dataset"):
        fresh.load_tracking_dataset()


def test_artifact_registry_and_tracking_loader(tmp_path):
    coords_path = tmp_path / "coords.npy"
    coords = np.arange(24, dtype=np.float32).reshape(4, 6)
    np.save(coords_path, coords)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text('{"datasets": {}}', encoding="utf-8")

    analysis_data = {
        "tracking_state": {
            "tracking_results": {
                "video_a.mp4": {
                    "id": "video_a_nose_body_tail",
                    "video_name": "video_a.mp4",
                    "video_path": "/tmp/video_a.mp4",
                    "labels": ["nose", "body", "tail"],
                    "coordinate_paths": {"raw": str(coords_path)},
                    "metadata_path": str(metadata_path),
                    "fps": 30.0,
                    "total_frames": 4,
                }
            }
        }
    }

    registry = build_artifact_registry(analysis_data)
    sdk = AnalysisSDK(analysis_data)
    dataset = sdk.load_tracking_dataset()
    listed_dataset = sdk.list_tracking_datasets()[0]
    dataset_from_listed_dict = sdk.load_tracking_dataset(listed_dataset)

    assert registry[0]["kind"] == "tracking_coordinates"
    assert registry[0]["shape"] == [4, 6]
    assert dataset["coords_3d"].shape == (4, 3, 2)
    assert dataset_from_listed_dict["coords_3d"].shape == (4, 3, 2)
    assert dataset["labels"] == ["nose", "body", "tail"]
    assert set(listed_dataset) == TRACKING_DATASET_ENTRY_KEYS
    assert set(dataset) == LOADED_TRACKING_DATASET_KEYS
    assert REMOVED_PUBLIC_TRACKING_KEYS.isdisjoint(listed_dataset)
    assert REMOVED_PUBLIC_TRACKING_KEYS.isdisjoint(dataset)
    assert dataset["confidence"] is None
    assert dataset["confidence_path"] is None
    older = sdk.load_tracking_dataset(include_interpolated_mask=True)
    assert older["interpolated_mask"] is None and older["interpolated_mask_path"] is None


@pytest.mark.parametrize("compacted", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_tracking_confidence_survives_compaction_and_matches_selected_dataset(tmp_path, compacted, filtered):
    from core.state_utils import compact_tracking_result_for_state

    raw_path, filtered_path = tmp_path / "raw.npy", tmp_path / "filtered.npy"
    confidence_path = tmp_path / "confidence.npy"
    np.save(raw_path, np.zeros((4, 4), dtype=np.float32))
    np.save(filtered_path, np.ones((4, 4), dtype=np.float32))
    scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, np.nan], [0.6, 0.4]], dtype=np.float32)
    np.save(confidence_path, scores)
    metadata_path = tmp_path / "metadata.json"
    record = {
        "id": "mouse_pose",
        "video_name": "mouse.mp4",
        "labels": ["nose", "body"],
        "coordinate_paths": {"raw": str(raw_path), "filtered": str(filtered_path)},
        "metadata_path": str(metadata_path),
        "dense_tracking": {
            "confidence_path": str(confidence_path),
            "output_label_order": ["nose", "body"],
            "bundle_dir": str(tmp_path / "weights_without_confidence"),
        },
    }
    # An unrelated dataset must not supply confidence simply because it is first.
    metadata_path.write_text(
        json.dumps(
            {
                "datasets": {
                    "other": {
                        **record,
                        "coordinate_paths": {"raw": str(tmp_path / "other.npy")},
                        "dense_tracking": {"confidence_path": str(tmp_path / "wrong.npy")},
                    },
                    "mouse_pose": record,
                }
            }
        )
    )
    live = compact_tracking_result_for_state(record) if compacted else record
    sdk = AnalysisSDK({"tracking_state": {"tracking_results": {"mouse.mp4": live}}})
    entry = sdk.select_tracking_datasets("mouse.mp4")[0]
    if not filtered:
        entry = next(d for d in sdk.list_tracking_datasets() if d["coordinate_key"] == "raw")
    accepted = sdk.accept_tracking_dataset(entry)
    # Use the same bound helper as generated REPL code.
    loaded = make_repl_globals(sdk.analysis_data)["load_tracking_dataset"](accepted)
    assert loaded["coordinate_key"] == ("filtered" if filtered else "raw")
    assert np.array_equal(loaded["confidence"], scores, equal_nan=True)
    assert loaded["confidence_path"] == str(confidence_path)
    assert loaded["label_indices"]["body"] == 1


def test_tracking_confidence_discovered_from_durable_metadata(tmp_path):
    directory = tmp_path / "long_term_memory" / "coordinates" / "mouse"
    directory.mkdir(parents=True)
    coords, conf = directory / "raw.npy", directory / "confidence.npy"
    np.save(coords, np.zeros((3, 2)))
    np.save(conf, np.full((3, 1), 0.7))
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "datasets": {
                    "mouse": {
                        "video_base": "mouse",
                        "labels": ["body"],
                        "coordinate_paths": {"raw": str(coords)},
                        "dense_tracking": {"confidence_path": str(conf)},
                    }
                }
            }
        )
    )
    sdk = AnalysisSDK({"experiment_root": str(tmp_path)})
    assert sdk.list_tracking_datasets()[0]["confidence_path"] == str(conf)
    assert np.array_equal(sdk.load_tracking_dataset()["confidence"], np.full((3, 1), 0.7))


@pytest.mark.parametrize("failure", ["missing", "frames", "columns", "labels", "dtype", "corrupt"])
def test_tracking_loader_rejects_invalid_declared_confidence(tmp_path, failure):
    coords, conf = tmp_path / "coords.npy", tmp_path / "confidence.npy"
    np.save(coords, np.zeros((3, 4)))
    scores = np.ones((3, 2))
    if failure == "frames":
        scores = scores[:2]
    elif failure == "columns":
        scores = scores[:, :1]
    elif failure == "dtype":
        scores = scores.astype(str)
    if failure != "missing":
        np.save(conf, scores)
    if failure == "corrupt":
        conf.write_bytes(b"invalid NPY")
    data = {
        "tracking_state": {
            "tracking_results": {
                "mouse.mp4": {
                    "video_name": "mouse.mp4",
                    "labels": ["nose", "body"],
                    "coordinate_paths": {"raw": str(coords)},
                    "dense_tracking": {
                        "confidence_path": str(conf),
                        "output_label_order": ["wrong", "body"] if failure == "labels" else ["nose", "body"],
                    },
                }
            }
        }
    }
    with pytest.raises(ValueError, match=r"[Cc]onfidence"):
        AnalysisSDK(data).load_tracking_dataset()


@pytest.mark.parametrize("aliased", [False, True])
def test_tracking_confidence_aligns_explicit_labels_and_preserves_alias_positions(tmp_path, aliased):
    coords, conf = tmp_path / "coords.npy", tmp_path / "confidence.npy"
    np.save(coords, np.zeros((2, 4)))
    np.save(conf, np.array([[0.1, 0.9], [0.2, 0.8]]))
    mask = tmp_path / "interpolated.npy"
    np.save(mask, np.array([[True, False], [False, True]]))
    dense = {
        "confidence_path": str(conf),
        "output_label_order": ["body", "nose"],
        "interpolated_mask_path": str(mask),
    }
    if aliased:
        dense.update(source_label_order=["nose", "body"], output_label_order=["point_a", "point_b"])
    data = {
        "tracking_state": {
            "tracking_results": {
                "mouse.mp4": {
                    "video_name": "mouse.mp4",
                    "labels": ["nose", "body"],
                    "coordinate_paths": {"raw": str(coords)},
                    "dense_tracking": dense,
                }
            }
        }
    }
    sdk = AnalysisSDK(data)
    assert "interpolated_mask" not in sdk.load_tracking_dataset()
    loaded = sdk.load_tracking_dataset(include_interpolated_mask=True)
    expected_mask = np.load(mask) if aliased else np.load(mask)[:, ::-1]
    assert np.array_equal(loaded["interpolated_mask"], expected_mask)
    assert loaded["interpolated_mask_path"] == str(mask)
    np.save(mask, np.array([[0.0, 1.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="interpolation mask"):
        sdk.load_tracking_dataset(include_interpolated_mask=True)
    expected = [[0.1, 0.9], [0.2, 0.8]] if aliased else [[0.9, 0.1], [0.8, 0.2]]
    assert np.array_equal(loaded["confidence"], expected)


def test_tracking_loader_prefers_filtered_coordinates_when_available(tmp_path):
    raw_path = tmp_path / "mouse_raw.npy"
    filtered_path = tmp_path / "mouse_filtered.npy"
    raw_coords = np.zeros((3, 2), dtype=np.float32)
    filtered_coords = np.ones((3, 2), dtype=np.float32) * 7
    np.save(raw_path, raw_coords)
    np.save(filtered_path, filtered_coords)

    analysis_data = {
        "tracking_state": {
            "tracking_results": {
                "mouse.mp4": {
                    "id": "mouse_body_center",
                    "video_name": "mouse.mp4",
                    "video_path": "/tmp/mouse.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {
                        "raw": str(raw_path),
                        "filtered": str(filtered_path),
                    },
                    "fps": 30.0,
                    "total_frames": 3,
                }
            }
        }
    }

    sdk = AnalysisSDK(analysis_data)
    dataset = sdk.load_tracking_dataset()
    raw_dataset = sdk.load_tracking_dataset(coordinate_key="raw")

    assert dataset["path"] == str(filtered_path)
    assert dataset["coordinate_key"] == "filtered"
    assert np.array_equal(dataset["coords_flat"], filtered_coords)
    assert raw_dataset["path"] == str(raw_path)
    assert np.array_equal(raw_dataset["coords_flat"], raw_coords)


def test_resolve_tracking_label_accepts_exact_and_unique_prefixed_labels():
    dataset = {
        "labels": [
            "mouse_nose",
            "mouse_head_center",
            "mouse_body_center",
            "mouse_tail_base",
        ]
    }

    assert AnalysisSDK.resolve_tracking_label(dataset, "nose") == "mouse_nose"
    assert AnalysisSDK.resolve_tracking_label(dataset["labels"], "mouse_body_center") == "mouse_body_center"
    assert AnalysisSDK.resolve_tracking_label(dataset, "Head center") == "mouse_head_center"


def test_loaded_tracking_label_indices_resolve_unique_suffixes(tmp_path):
    coords_path = tmp_path / "mouse.npy"
    np.save(coords_path, np.zeros((4, 6), dtype=np.float32))
    analysis_data = {
        "tracking_state": {
            "tracking_results": {
                "mouse.mp4": {
                    "id": "mouse_pose",
                    "video_name": "mouse.mp4",
                    "labels": ["mouse1_nose", "mouse1_body_center", "mouse1_tail_base"],
                    "coordinate_paths": {"raw": str(coords_path)},
                }
            }
        }
    }

    dataset = AnalysisSDK(analysis_data).load_tracking_dataset()

    assert dataset["label_indices"]["nose"] == 0
    assert dataset["label_indices"]["body_center"] == 1
    assert dataset["label_indices"]["mouse1_tail_base"] == 2


def test_loaded_tracking_label_indices_reject_ambiguous_suffixes(tmp_path):
    coords_path = tmp_path / "mice.npy"
    np.save(coords_path, np.zeros((4, 6), dtype=np.float32))
    analysis_data = {
        "tracking_state": {
            "tracking_results": {
                "mice.mp4": {
                    "id": "mice_pose",
                    "video_name": "mice.mp4",
                    "labels": ["mouse_1_nose", "mouse_2_nose", "mouse_1_body_center"],
                    "coordinate_paths": {"raw": str(coords_path)},
                }
            }
        }
    }

    indices = AnalysisSDK(analysis_data).load_tracking_dataset()["label_indices"]

    with pytest.raises(ValueError, match="ambiguous"):
        indices["nose"]
    with pytest.raises(ValueError, match="ambiguous"):
        indices.get("nose")
    assert indices["mouse_2_nose"] == 1


def test_resolve_tracking_label_rejects_ambiguous_multi_animal_suffix():
    labels = ["mouse_1_nose", "mouse_2_nose", "mouse_1_body_center"]

    with pytest.raises(ValueError, match="ambiguous"):
        AnalysisSDK.resolve_tracking_label(labels, "nose")

    assert AnalysisSDK.resolve_tracking_label(labels, "mouse_2_nose") == "mouse_2_nose"


def test_resolve_tracking_label_reports_available_labels_when_missing():
    with pytest.raises(KeyError, match=r"Available.*mouse_body_center"):
        AnalysisSDK.resolve_tracking_label(["mouse_body_center"], "tail_base")


def test_select_tracking_datasets_returns_one_preferred_dataset_per_video(tmp_path):
    mouse_a_raw_path = tmp_path / "mouse_a_raw.npy"
    mouse_b_raw_path = tmp_path / "mouse_b_raw.npy"
    mouse_b_filtered_path = tmp_path / "mouse_b_filtered.npy"
    np.save(mouse_a_raw_path, np.zeros((3, 2), dtype=np.float32))
    np.save(mouse_b_raw_path, np.ones((3, 2), dtype=np.float32))
    np.save(mouse_b_filtered_path, np.ones((3, 2), dtype=np.float32) * 7)

    analysis_data = {
        "tracking_state": {
            "tracking_results": {
                "Mouse_1_condition_A.mp4": {
                    "id": "mouse_a_body_center",
                    "video_name": "Mouse_1_condition_A.mp4",
                    "video_path": "/tmp/Mouse_1_condition_A.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {
                        "raw": str(mouse_a_raw_path),
                    },
                    "fps": 30.0,
                    "total_frames": 3,
                },
                "Mouse_2_condition_B.mp4": {
                    "id": "mouse_b_body_center",
                    "video_name": "Mouse_2_condition_B.mp4",
                    "video_path": "/tmp/Mouse_2_condition_B.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {
                        "raw": str(mouse_b_raw_path),
                        "filtered": str(mouse_b_filtered_path),
                    },
                    "fps": 30.0,
                    "total_frames": 3,
                },
            }
        }
    }

    sdk = AnalysisSDK(analysis_data)
    flat = sdk.list_tracking_datasets()
    selected = sdk.select_tracking_datasets(["Mouse_1_condition_A", "Mouse_2_condition_B.mp4"])

    assert len(flat) == 3
    assert len(selected) == 2
    assert [entry["video_name"] for entry in selected] == [
        "Mouse_1_condition_A.mp4",
        "Mouse_2_condition_B.mp4",
    ]
    assert [entry["coordinate_key"] for entry in selected] == ["raw", "filtered"]
    assert [entry["path"] for entry in selected] == [
        str(mouse_a_raw_path),
        str(mouse_b_filtered_path),
    ]


def test_tracking_registry_discovers_coordinate_metadata_when_state_is_stale(tmp_path):
    ltm_dir = tmp_path / "long_term_memory"
    coord_dir = ltm_dir / "coordinates" / "Mouse_1_condition_B"
    coord_dir.mkdir(parents=True)
    tracking_id = "Mouse_1_condition_B_mouse_body_center_mouse_nose"
    raw_path = coord_dir / f"{tracking_id}_raw.npy"
    speed_path = coord_dir / f"{tracking_id}_speed_px_per_sec.npy"
    coords = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.save(raw_path, coords)
    np.save(speed_path, np.arange(4, dtype=np.float32))
    metadata_path = coord_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "datasets": {
                    tracking_id: {
                        "id": tracking_id,
                        "video_base": "Mouse_1_condition_B",
                        "labels": ["mouse_body_center", "mouse_nose"],
                        "n_frames": 4,
                        "fps": 25.0,
                        "duration_seconds": 0.16,
                        "tracking_mode": "model_library_behaveagent_pose",
                        "coordinate_paths": {"raw": str(raw_path)},
                        "metric_paths": {"speed_px_per_sec": str(speed_path)},
                        "metadata_path": str(metadata_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    video_path = videos_dir / "Mouse_1_condition_B.mp4"
    video_path.write_bytes(b"")

    analysis_data = {
        "long_term_memory_dir": str(ltm_dir),
        "video_metadata": {
            "videos_folder": str(videos_dir),
            "videos": {
                "Mouse_1_condition_B.mp4": {
                    "path": str(video_path),
                    "tracking_status": "pending",
                }
            },
        },
        "analysis_context": {},
        "tracking_state": {"tracking_status": {"Mouse_1_condition_B.mp4": "pending"}},
    }

    sdk = AnalysisSDK(analysis_data)
    datasets = sdk.list_tracking_datasets()
    dataset = sdk.load_tracking_dataset("Mouse_1_condition_B")
    metric_artifacts = sdk.list_artifacts(kind="tracking_metric", label="Mouse_1_condition_B")

    assert len(datasets) == 1
    assert datasets[0]["video_name"] == "Mouse_1_condition_B.mp4"
    assert datasets[0]["labels"] == ["mouse_body_center", "mouse_nose"]
    assert datasets[0]["fps"] == 25.0
    assert datasets[0]["video_path"] == str(video_path)
    assert REMOVED_PUBLIC_TRACKING_KEYS.isdisjoint(datasets[0])
    assert dataset["coords_3d"].shape == (4, 2, 2)
    assert np.array_equal(dataset["coords_flat"], coords)
    assert sdk.resolve_artifact(dataset["id"])["discovered_from"] == "long_term_memory_coordinates"
    assert [item["metric"] for item in metric_artifacts] == ["speed_px_per_sec"]


def test_pointing_mask_loader(tmp_path):
    mask_path = tmp_path / "object_mask.h5d"
    mask = np.zeros((8, 9), dtype=np.uint8)
    mask[2:5, 3:6] = 1
    save_mask_h5d(mask_path, masks=mask)

    analysis_data = {
        "analysis_context": {
            "pointing_masks": {
                "object": {
                    "target": "object",
                    "mask_h5d": str(mask_path),
                    "area_px": int(mask.sum()),
                    "qa_status": "PASS",
                    "usable": True,
                }
            }
        }
    }

    sdk = AnalysisSDK(analysis_data)
    loaded = sdk.load_pointing_mask("object")

    assert loaded["mask"].shape == (8, 9)
    assert int(loaded["mask"].sum()) == 9


def test_pointing_mask_loader_normalizes_label_query(tmp_path):
    mask_path = tmp_path / "left_object_mask.h5d"
    mask = np.zeros((5, 6), dtype=np.uint8)
    mask[1:4, 2:5] = 1
    save_mask_h5d(mask_path, masks=mask)

    analysis_data = {
        "analysis_context": {
            "pointing_masks": {
                "left_object": {
                    "target": "left object",
                    "label": "left_object",
                    "mask_h5d": str(mask_path),
                    "area_px": int(mask.sum()),
                    "qa_status": "PASS",
                    "usable": True,
                }
            }
        }
    }

    loaded = AnalysisSDK(analysis_data).load_pointing_mask("the left object")

    assert loaded["label"] == "left_object"
    assert int(loaded["mask"].sum()) == 9


def test_load_video_frame_resolves_known_video_basename(monkeypatch, tmp_path):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    video_path = videos_dir / "RUN 04 - ID 496 - Y MAZE (2023-11-23).mp4"
    video_path.write_bytes(b"placeholder")
    analysis_data = {
        "video_metadata": {
            "videos_folder": str(videos_dir),
            "videos": {
                video_path.name: {"path": str(video_path)},
            },
        }
    }
    opened_paths = []

    class FakeVideoCapture:
        def __init__(self, path):
            opened_paths.append(path)

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 10
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return 0

        def set(self, prop, value):
            self.frame_index = value

        def read(self):
            frame_bgr = np.zeros((2, 3, 3), dtype=np.uint8)
            frame_bgr[0, 0] = [7, 19, 241]
            return True, frame_bgr

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)

    frame = AnalysisSDK(analysis_data).load_video_frame(video_path.name, frame_index=4)

    assert opened_paths == [str(video_path)]
    assert frame["video_path"] == str(video_path)
    assert frame["frame_index"] == 4
    assert frame["color_space"] == "RGB"
    np.testing.assert_array_equal(frame["frame"][0, 0], [241, 19, 7])


def test_safe_imread_has_rgb_only_public_contract(tmp_path):
    image_path = tmp_path / "color.png"
    image_bgr = np.zeros((2, 3, 3), dtype=np.uint8)
    image_bgr[0, 0] = [11, 37, 223]
    assert cv2.imwrite(str(image_path), image_bgr)

    image_rgb = AnalysisSDK({}).safe_imread(image_path)

    np.testing.assert_array_equal(image_rgb[0, 0], [223, 37, 11])


def test_resolve_video_path_uses_only_valid_inventory_video(tmp_path):
    video_path = tmp_path / "mouse.mp4"
    derived_path = tmp_path / "tracking_overlay.mp4"
    video_path.write_bytes(b"placeholder")
    derived_path.write_bytes(b"placeholder")
    analysis_data = {
        "video_inventory": {
            "videos": {
                video_path.name: {"path": str(video_path)},
                "missing.mp4": {"path": str(tmp_path / "missing.mp4")},
            },
        },
        "video_metadata": {
            "videos": {
                video_path.name: {"path": str(video_path)},
                derived_path.name: {"path": str(derived_path)},
                "missing.mp4": {"path": str(tmp_path / "missing.mp4")},
            },
        },
    }

    resolved = AnalysisSDK(analysis_data).resolve_video_path()

    assert resolved == str(video_path)


def test_resolve_video_path_accepts_registered_basename_and_rejects_ambiguous_stem(tmp_path):
    import pytest

    first = tmp_path / "a" / "mouse.mp4"
    second = tmp_path / "b" / "mouse.mov"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    analysis_data = {
        "active_video_path": str(first),
        "video_metadata": {
            "videos": {
                "mouse.mp4": {"path": str(first)},
                "mouse.mov": {"path": str(second)},
            }
        },
    }

    assert AnalysisSDK(analysis_data).resolve_video_path("mouse.mp4") == str(first)
    with pytest.raises(ValueError, match="ambiguous"):
        AnalysisSDK(analysis_data).resolve_video_path("mouse")


def test_resolve_video_path_accepts_experiment_relative_path(tmp_path):
    video_path = tmp_path / "videos" / "mouse.mp4"
    video_path.parent.mkdir()
    video_path.write_bytes(b"video")

    resolved = AnalysisSDK({"experiment_root": str(tmp_path)}).resolve_video_path("videos/mouse.mp4")

    assert resolved == str(video_path)


def test_pointing_point_helpers_return_latest_clean_coordinates():
    analysis_data = {
        "analysis_context": {
            "pointing_results": {
                "metadata_path": "/tmp/latest.json",
                "point_count": 2,
                "history_stored_in_metadata_files": True,
            },
            "pointing_points": {
                "left_ladder_line_point": {
                    "label": "left_ladder_line_point",
                    "x_px": 142,
                    "y_px": 548,
                    "qa_status": "PASS",
                    "usable": True,
                },
                "right_ladder_line_point": {
                    "label": "right_ladder_line_point",
                    "x_px": 828,
                    "y_px": 519,
                    "qa_status": "PASS",
                    "usable": True,
                },
            },
        }
    }

    sdk = AnalysisSDK(analysis_data)
    left = sdk.get_pointing_point("the left ladder")
    line = sdk.get_pointing_line("left_ladder_line_point", "right_ladder_line_point")
    globals_payload = make_repl_globals(analysis_data)

    assert left["xy_px"] == [142.0, 548.0]
    assert line["xy_px"].shape == (2, 2)
    assert line["xy_px"][1].tolist() == [828.0, 519.0]
    assert sorted(sdk.list_data()["pointing_points"]) == [
        "left_ladder_line_point",
        "right_ladder_line_point",
    ]
    assert "get_pointing_point" in globals_payload
    assert "load_pointing_points_for_video" in globals_payload


def test_pointing_helpers_expose_returned_points_when_requested_targets_missing():
    analysis_data = {
        "analysis_context": {
            "pointing_results": {
                "metadata_path": "/tmp/latest.json",
                "point_count": 2,
                "history_stored_in_metadata_files": True,
            },
            "pointing_points": {
                "requested_landmark": {
                    "label": "requested_landmark",
                    "x_px": float("nan"),
                    "y_px": float("nan"),
                    "missing": True,
                    "source": "requested_target",
                    "qa_status": "PASS",
                    "usable": True,
                },
                "returned_landmark": {
                    "label": "returned_landmark",
                    "x_px": 12.0,
                    "y_px": 34.0,
                    "missing": False,
                    "source": "returned",
                    "qa_status": "PASS",
                    "usable": True,
                },
            },
        }
    }

    sdk = AnalysisSDK(analysis_data)
    points = sdk.list_pointing_points()

    assert [point["label"] for point in points] == ["returned_landmark"]
    assert points[0]["xy_px"] == [12.0, 34.0]
    assert points[0]["source"] == "returned"


def test_pointing_run_helpers_load_per_video_metadata_points(tmp_path):
    exp_root = tmp_path / "experiment"
    pointing_dir = exp_root / "pointing"
    ltm_dir = exp_root / "long_term_memory"
    pointing_dir.mkdir(parents=True)
    ltm_dir.mkdir()
    videos_dir = exp_root / "videos"
    videos_dir.mkdir()
    video_a = videos_dir / "Mouse_1_condition_A.mp4"
    video_b = videos_dir / "Mouse_2_condition_B.mp4"
    video_a.write_bytes(b"")
    video_b.write_bytes(b"")

    def write_pointing(video_path, stamp, x):
        metadata_path = pointing_dir / f"{video_path.stem}_{stamp}_metadata.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "media": {
                        "source_type": "video_frame",
                        "source_path": str(video_path),
                        "frame_index": 123,
                    },
                    "targets": [
                        {
                            "label": "top_left_inner_arena_corner",
                            "x_px": x,
                            "y_px": 20,
                            "missing": False,
                            "qa_status": "PASS",
                            "usable": True,
                        },
                        {
                            "label": "top_right_inner_arena_corner",
                            "x_px": x + 10,
                            "y_px": 20,
                            "missing": False,
                            "qa_status": "PASS",
                            "usable": True,
                        },
                    ],
                    "artifacts": {
                        "source_image": str(pointing_dir / f"{video_path.stem}_{stamp}_source.png"),
                        "points_overlay": str(pointing_dir / f"{video_path.stem}_{stamp}_points_overlay.png"),
                    },
                }
            ),
            encoding="utf-8",
        )
        return metadata_path

    old_a = write_pointing(video_a, "20260523_100000_000000", 10)
    latest_a = write_pointing(video_a, "20260523_110000_000000", 30)
    write_pointing(video_b, "20260523_120000_000000", 50)

    analysis_data = {
        "experiment_root": str(exp_root),
        "long_term_memory_dir": str(ltm_dir),
        "video_metadata": {
            "videos_folder": str(videos_dir),
            "videos": {
                video_a.name: {"path": str(video_a)},
                video_b.name: {"path": str(video_b)},
            },
        },
        "analysis_context": {},
    }

    sdk = AnalysisSDK(analysis_data)
    runs = sdk.list_pointing_runs()
    a_runs = sdk.list_pointing_runs(video_a.name)
    latest = sdk.load_pointing_run(video_a.name)
    direct = sdk.load_pointing_run(str(old_a))
    points = sdk.load_pointing_points_for_video(video_a.name)
    data = sdk.list_data()

    assert len(runs) == 3
    assert len(a_runs) == 2
    assert latest["metadata_path"] == str(latest_a)
    assert "pointing_points" in latest
    assert "points_by_label" not in latest
    assert direct["metadata_path"] == str(old_a)
    assert points["top_left_inner_arena_corner"]["xy_px"] == [30.0, 20.0]
    assert points["top_right_inner_arena_corner"]["x_px"] == 40.0
    assert len(data["pointing_runs"]) == 3


def test_experiment_file_registry_and_text_loader_from_data_dir(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    table_path = data_dir / "measurements.csv"
    table_path.write_text("animal,velocity\nA,12.5\nB,8.4\n", encoding="utf-8")
    analysis_data = {"data_dir": str(data_dir), "analysis_context": {}}

    sdk = AnalysisSDK(analysis_data)
    files = sdk.list_experiment_files()
    loaded = sdk.load_experiment_file_text("measurements")
    globals_payload = make_repl_globals(analysis_data)

    assert files[0]["label"] == "measurements.csv"
    assert "velocity" in loaded["text"]
    assert "load_experiment_file_text" in globals_payload


def test_experiment_file_registry_includes_scientific_binary_pairs(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    set_path = data_dir / "recording.set"
    fdt_path = data_dir / "recording.fdt"
    set_path.write_bytes(b"MATLAB metadata")
    fdt_path.write_bytes(b"\x00\x00\x00\x00")

    sdk = AnalysisSDK({"data_dir": str(data_dir), "analysis_context": {}})
    files = sdk.list_experiment_files()

    assert [(item["label"], item["kind"], item["suffix"]) for item in files] == [
        ("recording.fdt", "scientific_binary", ".fdt"),
        ("recording.set", "scientific_binary", ".set"),
    ]
    with pytest.raises(KeyError, match="No readable experiment files"):
        sdk.load_experiment_file_text("recording.set")


def test_read_experiment_file_query_searches_full_text_before_clipping(tmp_path):
    from tools.interactive.experiment_file_reader import read_experiment_file

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    file_path = data_dir / "long_methods.txt"
    file_path.write_text(
        ("background filler\n\n" * 400)
        + "Methods: tracking was performed with DeepLabCut and 11 body parts were tagged, "
        + "including nose and tailbase markers for pose estimation.",
        encoding="utf-8",
    )
    state = {"analysis_data": {"data_dir": str(data_dir), "analysis_context": {}}}

    result = read_experiment_file.func(
        state=state,
        file="long_methods",
        query="what does it use to track keypoints",
        max_chars=1200,
    )

    assert "Relevant excerpts" in result
    assert "DeepLabCut" in result
    assert "11 body parts" in result


def test_read_experiment_file_extracts_opening_summary_from_full_document(tmp_path):
    from tools.interactive.experiment_file_reader import read_experiment_file

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    file_path = data_dir / "paper_without_abstract_heading.txt"
    file_path.write_text(
        "--- page 1 ---\n"
        "Article https://doi.org/10.0000/example\n"
        "A compact title about behavior\n"
        "and automated analysis\n"
        "Alice Example1, Bob Researcher2 & Casey Scientist3\n"
        "This study tests whether automated tracking can recover reliable behavior from complex video. "
        "We introduce a lightweight workflow that combines sparse labels with model-assisted review. "
        "The method improves difficult-frame coverage while keeping user effort low. "
        "Across several recordings, the workflow produces stable trajectories and useful summaries. "
        "Together, these results show that targeted document-style extraction should return the opening abstract.\n"
        "Introduction\n"
        "This later introduction text should not be returned as the abstract.\n"
        "--- page 2 ---\n"
        "More paper text.",
        encoding="utf-8",
    )
    state = {"analysis_data": {"data_dir": str(data_dir), "analysis_context": {}}}

    result = read_experiment_file.func(
        state=state,
        file="paper_without",
        query="please give me the abstract",
        max_chars=1200,
    )

    assert "## opening summary candidate" in result
    assert "This study tests whether automated tracking" in result
    assert "Alice Example" not in result
    assert "This later introduction text" not in result


def test_read_experiment_file_summarizes_table_structure_without_dumping_all_rows(tmp_path):
    from tools.interactive.experiment_file_reader import read_experiment_file

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    file_path = data_dir / "measurements.csv"
    rows = ["animal,velocity,zone"] + [f"A{i},{i * 0.5},center" for i in range(30)]
    file_path.write_text("\n".join(rows), encoding="utf-8")
    state = {"analysis_data": {"data_dir": str(data_dir), "analysis_context": {}}}

    result = read_experiment_file.func(
        state=state,
        file="measurements",
        query="velocity structure",
        max_chars=2000,
    )

    assert "## Table digest" in result
    assert "- Columns: 3" in result
    assert "`velocity`: float64" in result
    assert "Numeric summary" in result
    assert "A29,14.5" not in result


def test_video_segmentation_mask_frame_loader(tmp_path):
    mask_path = tmp_path / "segmentation_masks.h5d"
    masks = np.zeros((4, 1, 8, 9), dtype=np.uint8)
    masks[2, 0, 2:5, 3:6] = 1
    save_mask_h5d(mask_path, masks=masks)

    analysis_data = {
        "analysis_context": {
            "segmentation_results": {
                "video_name": "video_a",
                "mask_data": {"masks": str(mask_path)},
            }
        }
    }

    sdk = AnalysisSDK(analysis_data)
    listed = sdk.list_segmentation_masks()
    loaded = sdk.load_segmentation_mask_frame(2, 0)

    assert listed[0]["shape"] == [4, 1, 8, 9]
    assert loaded["mask"].shape == (8, 9)
    assert loaded["area_px"] == 9


def test_rigid_temporal_mask_track_uses_per_video_segmentation_registry(tmp_path):
    mask_path = tmp_path / "rigid_object_track.h5d"
    reference = np.zeros((8, 9), dtype=np.uint8)
    reference[2:5, 3:6] = 1
    translations = np.asarray([[0, 0], [2, 1], [-1, 0]], dtype=np.float32)
    save_rigid_mask_track_h5d(
        mask_path,
        reference_mask=reference,
        translations_px=translations,
        centroids=np.asarray([[[4, 3]], [[6, 4]], [[3, 3]]], dtype=np.float32),
        attrs={"video_name": "video_a.mp4", "object_label": "novel_object_round"},
    )

    analysis_data = {
        "segmentation_state": {
            "segmentation_results": {
                "video_a.mp4": {
                    "video_name": "video_a.mp4",
                    "video_path": str(tmp_path / "video_a.mp4"),
                    "frames_processed": 3,
                    "representation": "rigid_translation_mask_track",
                    "object_labels": ["novel_object_round"],
                    "created_by": "reviewed_mask_rigid_translation",
                    "mask_data": {"masks": str(mask_path)},
                }
            }
        }
    }

    sdk = AnalysisSDK(analysis_data)
    listed = sdk.list_segmentation_masks()
    base = sdk.load_segmentation_mask_frame(0, dataset_id="video_a")
    moved = sdk.load_segmentation_mask_frame(1, dataset_id="video_a")
    moved_left = sdk.load_segmentation_mask_frame(2, dataset_id="video_a")

    assert listed[0]["shape"] == [3, 1, 8, 9]
    assert listed[0]["representation"] == "rigid_translation_mask_track"
    assert listed[0]["object_labels"] == ["novel_object_round"]
    assert np.argwhere(base["mask"] > 0).min(axis=0).tolist() == [2, 3]
    assert np.argwhere(moved["mask"] > 0).min(axis=0).tolist() == [3, 5]
    assert np.argwhere(moved_left["mask"] > 0).min(axis=0).tolist() == [2, 2]
    assert base["area_px"] == moved["area_px"] == moved_left["area_px"] == 9


def test_repl_globals_expose_loader_api(tmp_path):
    analysis_data = {"analysis_context": {}}
    globals_payload = make_repl_globals(analysis_data)

    assert "list_data" in globals_payload
    assert "list_tracking_models" in globals_payload
    assert "publish_result" in globals_payload
    assert "remember_result" in globals_payload
    assert "select_tracking_datasets" in globals_payload
    assert "load_tracking_dataset" in globals_payload
    assert "resolve_tracking_label" in globals_payload
    assert "load_segmentation_mask_frame" in globals_payload
    assert globals_payload["list_data"]()["artifact_count"] == 0


def test_tracking_model_inventory_defaults_to_shared_registry(
    monkeypatch,
    tmp_path,
):
    analysis_data = {
        "long_term_memory_dir": str(tmp_path / "long_term_memory"),
    }
    shared_card = {
        "id": "shared-model",
        "display_name": "Shared mouse model",
        "description": "Tracks a mouse.",
        "enabled": True,
        "status": "indexed_for_reuse",
        "scope": "experiment_shared",
        "created_at": "2026-07-01T12:00:00",
        "source_videos": ["/data/a.mp4", "/data/b.mp4"],
        "tracking_schema": {
            "object_count": 1,
            "object_names": ["mouse"],
            "keypoint_names": ["body_center", "tail_base"],
        },
        "groups": [{"large_diagnostics": list(range(100))}],
    }
    monkeypatch.setattr(
        "tools.interactive.tracking_model_library.list_model_cards",
        lambda _analysis_data: [shared_card],
    )

    models = AnalysisSDK(analysis_data).list_tracking_models()

    assert models == [
        {
            "id": "shared-model",
            "display_name": "Shared mouse model",
            "description": "Tracks a mouse.",
            "enabled": True,
            "status": "indexed_for_reuse",
            "scope": "experiment_shared",
            "inventory_scope": "shared",
            "created_at": "2026-07-01T12:00:00",
            "object_count": 1,
            "object_names": ["mouse"],
            "keypoint_names": ["body_center", "tail_base"],
            "source_video_count": 2,
            "source_videos": [
                {"video_name": "a.mp4", "video_path": "/data/a.mp4"},
                {"video_name": "b.mp4", "video_path": "/data/b.mp4"},
            ],
            "card_path": "",
        }
    ]
    assert "groups" not in models[0]


def test_tracking_model_inventory_uses_local_snapshots_only_when_explicit(
    monkeypatch,
    tmp_path,
):
    long_term_memory = tmp_path / "long_term_memory"
    local_bundle = long_term_memory / "model_inputs" / "local-model"
    local_bundle.mkdir(parents=True)
    local_card_path = local_bundle / "model_card.json"
    local_card_path.write_text(
        json.dumps(
            {
                "id": "local-model",
                "display_name": "Local snapshot",
                "source_videos": ["/data/local.mp4"],
                "tracking_schema": {
                    "object_count": 1,
                    "object_names": ["mouse"],
                    "keypoint_names": ["body_center"],
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "tools.interactive.tracking_model_library.list_model_cards",
        lambda _analysis_data: [{"id": "shared-model"}],
    )
    sdk = AnalysisSDK({"long_term_memory_dir": str(long_term_memory)})

    assert [item["id"] for item in sdk.list_tracking_models()] == ["shared-model"]
    local = sdk.list_tracking_models(scope="experiment")
    assert [item["id"] for item in local] == ["local-model"]
    assert local[0]["inventory_scope"] == "experiment_snapshot"
    assert local[0]["card_path"] == str(local_card_path.resolve())


def test_publish_result_stores_compact_repl_memory():
    analysis_data = {"analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)
    arr = np.arange(12).reshape(3, 4)

    record = sdk.publish_result(
        "shape check",
        facts={"dataset": "coords"},
        metrics={"mean": float(arr.mean())},
        data=arr,
    )

    stored = analysis_data["analysis_context"]["python_repl_results"]
    assert stored[-1]["id"] == record["id"]
    assert stored[-1]["data"]["shape"] == [3, 4]
    assert stored[-1]["data"]["dtype"] == "int64"

    sdk.remember_result({"answer": 42})
    assert analysis_data["analysis_context"]["python_repl_results"][-1]["data"]["answer"] == 42


def test_publish_result_accepts_title_plus_positional_data():
    analysis_data = {"analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)

    record = sdk.publish_result("shape check", {"rows": 10, "columns": 2})

    assert record["title"] == "shape check"
    assert record["data"] == {"rows": 10, "columns": 2}


def test_repl_success_context_is_structured_not_raw_stdout(tmp_path):
    log_path = str(tmp_path / "python_repl.log")
    stdout = "shape=(7500, 2)\ndtype=float32\n" + ("raw line\n" * 40)

    content = _compact_repl_success(stdout, ["/tmp/plot.png"], log_path, [])

    assert content.startswith("REPL_RESULT_MEMORY")
    assert "stdout_facts" in content
    assert "shape=(7500, 2)" in content
    assert "raw line\nraw line" not in content
    assert log_path in content


def test_current_repl_tool_call_args_are_redacted_but_result_stays_paired():
    from langchain_openai.chat_models.base import _convert_message_to_dict

    generated_code = "print('large generated code should not stay in context')\n" * 100
    result = "REPL_RESULT_MEMORY\n" + json.dumps(
        {
            "status": "success",
            "stdout_facts": ["coords_flat shape=(7500, 2)"],
            "published_results": [],
        }
    )
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "python_repl_tool",
                    "args": {"query": generated_code},
                    "id": "repl-call",
                }
            ],
        ),
        ToolMessage(content=result, tool_call_id="repl-call", name="python_repl_tool"),
    ]

    prepared = prepare_messages_for_context(messages)
    cleaned = clean_orphan_tool_messages(prepared)
    request_message = _convert_message_to_dict(prepared[0])

    assert len(cleaned) == 2
    assert cleaned[1].tool_call_id == "repl-call"
    assert "large generated code should not stay" not in json.dumps(prepared, default=str)
    assert "original_query_chars=" in prepared[0].tool_calls[0]["args"]["query"]
    assert "original_query_chars=" in request_message["tool_calls"][0]["function"]["arguments"]
    assert "coords_flat shape=(7500, 2)" in prepared[1].content


def test_repl_result_memory_preserves_facts_and_published_results_when_compacted():
    payload = {
        "status": "success",
        "stdout_chars": 1200,
        "full_log": "/tmp/python_repl.log",
        "generated_plot_count": 1,
        "artifacts": ["/tmp/plot.png", "/tmp/center_vs_periphery.json"],
        "stdout_facts": [
            "dataset keys: ['id', 'path', 'coordinate_key', 'coords_flat', 'coords_3d']",
            "coords_flat type= ndarray shape= (7500, 2) dtype= float32",
        ],
        "json_results": [],
        "published_results": [
            {
                "title": "Python REPL result",
                "data": {
                    "center_periphery_results": [
                        {"video": "Mouse_A.mp4", "time_in_center_s": 9.24},
                        {"video": "Mouse_B.mp4", "time_in_center_s": 9.92},
                    ]
                },
            }
        ],
        "note": "Full stdout is saved in the log.",
    }
    content = "REPL_RESULT_MEMORY\n" + json.dumps(payload, indent=2)
    messages = [ToolMessage(content=content, tool_call_id="repl-call", name="python_repl_tool")]

    prepared = prepare_messages_for_context(messages, tool_context_chars=500)

    assert prepared[0].content.startswith("REPL_RESULT_MEMORY")
    assert "TOOL_CONTEXT_SUMMARY" not in prepared[0].content
    assert "coords_flat type= ndarray shape= (7500, 2)" in prepared[0].content
    assert "time_in_center_s" in prepared[0].content
    assert "9.24" in prepared[0].content


def test_paradigm_identification_tool_message_becomes_state_receipt():
    saved_path = "/tmp/long_term_memory/paradigm/nort_paradigm.json"
    card_payload = {
        "type": "paradigm_identification_card",
        "label": "object_interaction_open_field",
        "behavioral_goals": ["object investigation bouts"],
    }
    content = (
        "[paradigm-card] " + json.dumps(card_payload) + "\n"
        "# Experimental Paradigm Identification\n\n"
        "**Paradigm:** `object_interaction_open_field` (exploration)\n\n"
        "## Competing Hypotheses\n"
        "very long hypothesis report that should not be carried forward\n"
        "## Behavioral Goals\n"
        "- object investigation bouts\n"
        "- center vs perimeter occupancy\n"
        f"*Saved to: `{saved_path}`*"
    )
    messages = [
        ToolMessage(
            content=content,
            tool_call_id="paradigm-call",
            name="paradigm_identification",
            status="success",
        )
    ]

    prepared = prepare_messages_for_context(messages)
    compact = prepared[0].content

    assert compact.startswith("TOOL_RESULT")
    assert "tool=paradigm_identification" in compact
    assert (
        "state_updated=analysis_context.paradigm_state,analysis_context.scene,analysis_context.video_scene"
        in compact
    )
    assert saved_path in compact
    assert "Competing Hypotheses" not in compact
    assert "object investigation bouts" not in compact
    assert "[paradigm-card]" not in compact
    assert len(compact) < 500


def test_many_current_run_repl_results_do_not_accumulate_context():
    messages = []
    for idx in range(30):
        call_id = f"repl-call-{idx}"
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": f"print('generated code {idx}')"},
                        "id": call_id,
                    }
                ],
            )
        )
        payload = {
            "status": "success",
            "stdout_chars": 4000 + idx,
            "full_log": f"/tmp/python_repl_{idx}.log",
            "generated_plot_count": 0,
            "stdout_facts": [
                f"call {idx} shape=(7500, 2)",
                f"call {idx} count={idx}",
            ],
            "published_results": [
                {
                    "title": "Bulky result that should not repeat forever",
                    "data": {"rows": [{"i": i, "value": i * idx} for i in range(50)]},
                }
            ],
        }
        messages.append(
            ToolMessage(
                content="REPL_RESULT_MEMORY\n" + json.dumps(payload, indent=2),
                tool_call_id=call_id,
                name="python_repl_tool",
            )
        )

    prepared = prepare_messages_for_context(messages)
    repl_tool_messages = [
        msg for msg in prepared if isinstance(msg, ToolMessage) and msg.name == "python_repl_tool"
    ]
    joined = "\n".join(msg.content for msg in repl_tool_messages)

    assert len(repl_tool_messages) == 30
    assert joined.count("REPL_CONTEXT_OMITTED") >= 25
    assert "call 0 shape=(7500, 2)" not in joined
    assert "call 29 shape=(7500, 2)" in joined
    assert len(joined) < 9000


def test_repl_error_classifier_gives_recovery_hint():
    analysis_data = {"analysis_context": {"artifacts": [{"kind": "tracking_coordinates"}]}}
    summary = _classify_repl_error("KeyError: 'tracking_paths'", analysis_data)

    assert "REPL_ERROR_SUMMARY" in summary
    assert "missing_key" in summary
    assert "loader helpers" in summary


def test_repl_error_classifier_names_tracking_dataset_coordinate_keys():
    analysis_data = {"analysis_context": {"artifacts": [{"kind": "tracking_coordinates"}]}}

    summary = _classify_repl_error("KeyError: 'coords'", analysis_data)

    assert "missing_tracking_coordinate_key" in summary
    assert "coordinate_key" in summary
    assert "coords_flat" in summary
    assert "coords_3d" in summary
    assert "fps" in summary
    assert "coordinates" in summary


def test_repl_error_classifier_uses_accepted_tracking_label_indices():
    analysis_data = {
        "analysis_context": {
            "accepted_tracking_datasets": {
                "mouse_raw": {
                    "id": "mouse_raw",
                    "labels": ["mouse1_nose", "mouse1_body_center", "mouse1_tail_base"],
                }
            }
        }
    }

    summary = _classify_repl_error("KeyError: 'nose'", analysis_data)

    assert "missing_tracking_label" in summary
    assert "dataset['label_indices']" in summary
    assert "mouse1_nose" in summary


def test_repl_error_classifier_recovers_from_undefined_repl_variable():
    summary = _classify_repl_error("NameError: name 'selected_id' is not defined", {"analysis_context": {}})

    assert "undefined_variable" in summary
    assert "same REPL cell" in summary
    assert "load_tracking_dataset(record)" in summary
    assert "get_accepted_tracking_dataset" in summary


def test_repl_error_classifier_warns_process_video_upload_is_not_repl_helper():
    summary = _classify_repl_error(
        "NameError: name 'process_video_upload' is not defined",
        {"analysis_context": {}},
    )

    assert "unavailable_repl_helper" in summary
    assert "process_video_upload" in summary
    assert "not available inside python_repl_tool" in summary
    assert "load_tracking_dataset" in summary
    assert "fps" in summary


def test_repl_error_classifier_points_to_per_video_pointing_runs():
    summary = _classify_repl_error("KeyError: 'top_left_inner_arena_corner'", {"analysis_context": {}})

    assert "missing_key" in summary
    assert "load_pointing_points_for_video" in summary
    assert "x_px" in summary
    assert "y_px" in summary


def test_repl_error_classifier_handles_common_repl_mistakes():
    analysis_data = {"analysis_context": {}}

    publish_summary = _classify_repl_error(
        "TypeError: AnalysisSDK.publish_result() takes from 1 to 2 positional arguments but 3 were given",
        analysis_data,
    )
    assert "publish_result_call_shape" in publish_summary
    assert "metrics=metrics" in publish_summary

    broadcast_summary = _classify_repl_error(
        "ValueError: operands could not be broadcast together with shapes (960,960) (1509,1446)",
        analysis_data,
    )
    assert "array_shape_broadcast_mismatch" in broadcast_summary
    assert "Resize masks" in broadcast_summary


def test_repl_error_classifier_gives_staged_recovery_for_syntax_error():
    summary = _classify_repl_error(
        "ValueError: Syntax error before execution: unexpected character "
        "after line continuation character (<unknown>, line 285)",
        {"analysis_context": {}},
    )

    assert "syntax_error" in summary
    assert "exact reported syntax line" in summary
    assert "publish validated metrics first" in summary


def test_repl_error_classifier_handles_dataframe_missing_columns():
    summary = _classify_repl_error(
        "KeyError: \"['n_frames', 'fps', 'duration_s'] not in index\"",
        {"analysis_context": {}},
    )

    assert "dataframe_missing_columns" in summary
    assert "df.columns" in summary
    assert "load_tracking_dataset" in summary
    assert "flat 2D arrays" in summary


def test_repl_error_classifier_suggests_normalized_tracking_label():
    summary = _classify_repl_error(
        "RuntimeError: Missing required label body_center; labels=['mouse_body_center', 'mouse_nose', 'mouse_tail_base']",
        {"analysis_context": {}},
    )

    assert "missing_tracking_label" in summary
    assert "body_center" in summary
    assert "mouse_body_center" in summary
    assert "available_labels" in summary


def test_safe_imshow_rejects_object_arrays_with_recovery_hint():
    sdk = AnalysisSDK({})
    bad_image = np.array([{"not": "pixels"}], dtype=object)

    with pytest.raises(TypeError, match="object-dtype"):
        sdk.safe_imshow(bad_image)

    summary = _classify_repl_error("TypeError: Image data of dtype object cannot be converted to float", {})
    assert "invalid_image_array_dtype" in summary
    assert "safe_imshow" in summary


def test_repl_error_classifier_points_to_pointing_helpers_for_unpack_errors():
    summary = _classify_repl_error(
        "pointing_points = get_pointing_point('object')\nValueError: too many values to unpack (expected 2)",
        {},
    )

    assert "point_or_shape_unpack_error" in summary
    assert "get_pointing_point" in summary


def test_repl_error_classifier_keeps_generic_unpack_errors_generic():
    summary_text = _classify_repl_error(
        "for text, scale in lines:\nValueError: too many values to unpack (expected 2)",
        {},
    )
    summary = json.loads(summary_text.split("\n", 1)[1])

    assert summary["type"] == "sequence_unpack_error"
    assert "Inspect one item" in summary["suggested_next_step"]


def test_repl_error_classifier_resolves_prefixed_tracking_label():
    summary_text = _classify_repl_error(
        "KeyError: 'nose'",
        {
            "analysis_context": {
                "tracking_results": {
                    "latest": {
                        "labels": [
                            "mouse_nose",
                            "mouse_head_center",
                            "mouse_body_center",
                        ]
                    }
                }
            }
        },
    )

    assert '"type": "missing_tracking_label"' in summary_text
    assert '"suggested_label": "mouse_nose"' in summary_text


def test_small_tool_output_is_preserved_for_context():
    content = "REPL_ERROR_SUMMARY\n" + ("x" * 1200)
    messages = [
        ToolMessage(
            content=content,
            tool_call_id="tool-1",
            name="python_repl_tool",
            status="error",
        )
    ]

    prepared = prepare_messages_for_context(messages)

    assert len(prepared[0].content) == len(content)
    assert prepared[0].status == "error"


def test_large_tool_output_is_compacted_for_model_context():
    content = "important line\n" + ("verbose output\n" * 1000) + "Saved to: /tmp/result.json\n"
    messages = [
        ToolMessage(
            content=content,
            tool_call_id="tool-1",
            name="python_repl_tool",
            artifact=["/tmp/full.log"],
            status="success",
        )
    ]

    prepared = prepare_messages_for_context(messages, tool_context_chars=1200)
    compact = prepared[0].content

    assert "TOOL_CONTEXT_SUMMARY" in compact
    assert "original_chars=" in compact
    assert "/tmp/full.log" in compact
    assert len(compact) < len(content)
    assert prepared[0].tool_call_id == "tool-1"


def test_current_visual_inspect_context_is_compact_and_redacts_call_args():
    from langchain_openai.chat_models.base import _convert_message_to_dict

    custom_prompt = (
        "This image is the QA overlay produced by the pointing tool. Check every "
        "outer arena corner and explain any bad placement."
    )
    image_path = "/tmp/Mouse_2_condition_C_points_overlay.png"
    raw_visual_call = {
        "id": "visual-call",
        "type": "function",
        "function": {
            "name": "visual_inspect_tool",
            "arguments": json.dumps(
                {
                    "inspection_type": "images",
                    "image_paths": [image_path],
                    "custom_prompt": custom_prompt,
                }
            ),
        },
    }
    verbose_result = f"""## Visual Inspection Results

**Inspection Type:** images
**Images Analyzed:** 1
**Analysis Goal:** general_inspection
**Prompt Source:** custom_prompt

### Analysis Results:
PARTIAL

- Top-left: appears correctly placed on the outer arena corner.
- Bottom-left: misplaced.

Issue:
- The bottom-left point is not on the true outer bottom-left corner.

### Images Analyzed:
- {image_path}
"""
    messages = [
        AIMessage(
            content="",
            additional_kwargs={"tool_calls": [raw_visual_call]},
            tool_calls=[
                {
                    "name": "visual_inspect_tool",
                    "args": {
                        "inspection_type": "images",
                        "image_paths": [image_path],
                        "custom_prompt": custom_prompt,
                    },
                    "id": "visual-call",
                }
            ],
        ),
        ToolMessage(content=verbose_result, tool_call_id="visual-call", name="visual_inspect_tool"),
    ]

    prepared = prepare_messages_for_context(messages)
    request_message = _convert_message_to_dict(prepared[0])

    assert prepared[0].tool_calls[0]["args"] == {}
    assert json.loads(request_message["tool_calls"][0]["function"]["arguments"]) == {}
    assert "VISUAL_INSPECTION_RESULT" in prepared[1].content
    assert "status=PARTIAL" in prepared[1].content
    assert "reason=The bottom-left point is not on the true outer bottom-left corner." in prepared[1].content
    assert custom_prompt not in json.dumps(prepared, default=str)
    assert image_path not in prepared[1].content
    assert "Top-left: appears correctly placed" not in prepared[1].content


def test_visual_inspect_compaction_handles_explicit_qa_status_line():
    content = """## Visual Inspection Results

### Analysis Results:
QA_STATUS: PASS
The overlay point is on the intended arena corner.
"""
    messages = [
        ToolMessage(content=content, tool_call_id="visual-call", name="visual_inspect_tool"),
    ]

    prepared = prepare_messages_for_context(messages)

    assert prepared[0].content == (
        "VISUAL_INSPECTION_RESULT\nstatus=PASS\nreason=The overlay point is on the intended arena corner."
    )


def test_visual_inspect_compaction_preserves_descriptive_setup_findings():
    content = """## Visual Inspection Results

**Inspection Type:** video_frames
**Images Analyzed:** 3
**Analysis Goal:** understand experimental setup
**Prompt Source:** custom_prompt

### Analysis Results:
This is not a standard flat-floor arena. It appears to be a spherical treadmill / ball setup for a single albino mouse.

The camera is fixed from a frontal, slightly elevated viewpoint. The mouse is on a large white spherical treadmill inside a dark chamber.

The main visible stimuli are a bright white circle on the left and a bright white square on the right, likely images on display screens or illuminated panels.

Uncertainty: head fixation is suggested by the central mount, but it cannot be confirmed from these frames alone.

### Images Analyzed:
- frame_000000.png
- frame_001000.png
- frame_002000.png
"""
    messages = [
        ToolMessage(content=content, tool_call_id="visual-call", name="visual_inspect_tool"),
    ]

    prepared = prepare_messages_for_context(messages)

    assert prepared[0].content.startswith("VISUAL_INSPECTION_RESULT\nmode=descriptive\nsummary=")
    assert "status=UNKNOWN" not in prepared[0].content
    assert "spherical treadmill" in prepared[0].content
    assert "single albino mouse" in prepared[0].content
    assert "bright white circle on the left" in prepared[0].content
    assert "bright white square on the right" in prepared[0].content
    assert "head fixation" in prepared[0].content
    assert "Images Analyzed" not in prepared[0].content


def test_context_summary_counts_tool_call_args():
    messages = [
        AIMessage(
            content="",
            tool_calls=[{"name": "python_repl_tool", "args": {"query": "x" * 200}, "id": "call-1"}],
        )
    ]

    from core.message_utils import summarize_context_messages

    summary = summarize_context_messages(messages)

    assert summary["total_chars"] >= 200
    assert summary["largest_messages"][0]["tool_call_chars"] >= 200


def test_tracking_state_compaction_removes_duplicate_video_results():
    metrics = {f"distance_feature_{i}": f"/tmp/metric_{i}.npy" for i in range(200)}
    metrics["speed_px_per_sec"] = "/tmp/speed.npy"
    result = {
        "id": "video_body_center",
        "video_name": "video.mp4",
        "video_path": "/tmp/video.mp4",
        "metadata_path": "/tmp/metadata.json",
        "coordinate_paths": {"raw": "/tmp/coords.npy"},
        "metric_paths": metrics,
    }
    analysis_data = {
        "analysis_context": {"tracking_results": result},
        "tracking_state": {"tracking_results": {"video.mp4": result}},
        "video_metadata": {"videos": {"video.mp4": {"tracking_results": result}}},
    }

    compact_analysis_data_inplace(analysis_data)

    context_result = analysis_data["analysis_context"]["tracking_results"]
    state_result = analysis_data["tracking_state"]["tracking_results"]["video.mp4"]
    assert "tracking_results" not in analysis_data["video_metadata"]["videos"]["video.mp4"]
    assert context_result["scope"] == "single_video"
    assert context_result["latest"]["metric_count"] == 201
    assert "metric_paths" not in context_result["latest"]
    assert state_result["metric_paths_compacted"] is True
    assert len(state_result["metric_paths"]) == 1
    assert state_result["metric_path_count"] == 201


def test_compaction_synchronizes_video_inventory_status_from_tracking_state():
    analysis_data = {
        "video_metadata": {
            "videos": {
                "video.mp4": {
                    "processed": True,
                    "tracking_status": "completed",
                }
            }
        },
        "video_inventory": {
            "videos": {
                "video.mp4": {
                    "processed": False,
                    "tracking_status": "pending",
                }
            }
        },
        "tracking_state": {
            "processed_videos": ["video.mp4"],
            "tracking_status": {"video.mp4": "completed"},
            "tracking_results": {},
        },
    }

    compact_analysis_data_inplace(analysis_data)

    inventory_entry = analysis_data["video_inventory"]["videos"]["video.mp4"]
    assert inventory_entry["processed"] is True
    assert inventory_entry["tracking_status"] == "completed"


def test_compaction_keeps_untracked_inventory_entries_pending():
    analysis_data = {
        "video_metadata": {
            "videos": {
                "pending.mp4": {
                    "processed": False,
                    "tracking_status": "pending",
                }
            }
        },
        "video_inventory": {
            "videos": {
                "pending.mp4": {
                    "processed": True,
                    "tracking_status": "completed",
                }
            }
        },
        "tracking_state": {
            "processed_videos": [],
            "tracking_status": {"pending.mp4": "pending"},
            "tracking_results": {},
        },
    }

    compact_analysis_data_inplace(analysis_data)

    inventory_entry = analysis_data["video_inventory"]["videos"]["pending.mp4"]
    assert inventory_entry["processed"] is False
    assert inventory_entry["tracking_status"] == "pending"


def test_graph_tool_wrapper_merges_command_tool_updates():
    from graph import _call_tools

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_repl_tool",
                        "args": {"query": "print(list_data())"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "analysis_data": {"analysis_context": {}},
    }

    result = _call_tools(state, {"configurable": {}})

    assert isinstance(result, dict)
    assert result["messages"][0].name == "python_repl_tool"
    assert "artifacts" in result["analysis_data"]["analysis_context"]


def test_repl_error_context_is_compact_and_log_backed(tmp_path):
    full_error = "Error executing code: boom\n" + ("Traceback frame\n" * 200)
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    log_path = _write_repl_log(
        analysis_data,
        query="raise RuntimeError('boom')",
        status="error",
        error_text=full_error,
    )

    compact = _compact_repl_error(full_error, analysis_data, log_path)
    registry = build_artifact_registry(analysis_data)

    assert log_path
    assert "REPL_ERROR_SUMMARY" in compact
    assert "Full traceback/log:" in compact
    assert len(compact) < len(full_error)
    assert any(item["kind"] == "python_repl_log" and item["path"] == log_path for item in registry)


def test_repl_error_context_truncates_large_json_exception_payload(tmp_path):
    giant_answer = {
        "bouts": [
            {
                "start_time_s": round(i * 0.5, 3),
                "end_time_s": round(i * 0.5 + 0.25, 3),
                "duration_s": 0.25,
                "target_object": "right_novel_object",
            }
            for i in range(100)
        ],
        "summary_by_object": {"right_novel_object": {"bout_count": 100, "total_interaction_time_s": 25.0}},
    }
    giant_text = json.dumps(giant_answer)
    full_error = f"Error executing code: {giant_text}\nTraceback:\nTraceback frame\nException: {giant_text}"

    compact = _compact_repl_error(
        full_error,
        {"experiment_root": str(tmp_path), "analysis_context": {}},
        str(tmp_path / "python_repl_error.log"),
    )

    assert len(compact) < 1200
    assert giant_text not in compact
    assert "truncated" in compact
    assert "Full traceback/log:" in compact


def test_repl_error_context_includes_stdout_facts_from_failed_inspection(tmp_path):
    full_error = "Error executing code: 'coordinates'\nTraceback frame"
    stdout = "dataset keys: ['id', 'coordinate_key', 'coords_flat']\ncoords_flat shape=(7500, 2)\n"
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    compact = _compact_repl_error(full_error, analysis_data, "/tmp/error.log", stdout=stdout)

    assert "stdout_facts_before_error" in compact
    assert "dataset keys: ['id', 'coordinate_key', 'coords_flat']" in compact
    assert "coords_flat shape=(7500, 2)" in compact


def test_repl_stdout_facts_compacts_long_tracking_artifact_dict():
    line = str(
        {
            "id": "tracking_coordinates:Mouse_1_condition_A.mp4:raw",
            "kind": "tracking_coordinates",
            "label": "Mouse_1_condition_A.mp4",
            "key": "raw",
            "path": "/very/long/path/Mouse_1_condition_A_mouse_body_center_raw.npy",
            "exists": True,
            "shape": [7500, 2],
            "dtype": "float32",
            "size_bytes": 60128,
            "source_video": "/very/long/path/Mouse_1_condition_A.mp4",
            "source_frame": None,
            "created_by": "tracking_and_pose_estimation",
            "metadata_path": "/very/long/path/metadata.json",
            "labels": ["mouse_body_center"],
            "fps": 25.0,
            "total_frames": 7500,
            "tracking_mode": "model_library_behaveagent_pose",
            "video_name": "Mouse_1_condition_A.mp4",
            "video_path": "/very/long/path/Mouse_1_condition_A.mp4",
        }
    )

    facts = _extract_stdout_facts(line)

    assert facts == [
        "tracking_coordinates video=Mouse_1_condition_A.mp4 key=raw shape=[7500, 2] dtype=float32 fps=25.0 labels=['mouse_body_center'] path=Mouse_1_condition_A_mouse_body_center_raw.npy"
    ]


def test_repl_helper_signatures_accept_documented_call_shapes():
    """The system prompt and agent context document these exact call shapes.

    Models copy the documentation verbatim, so a helper that rejects a
    documented keyword is a guaranteed runtime failure (benchmarks showed
    repeated ``TypeError: unexpected keyword argument 'video'``). This pins the
    prompt-facing contract against signature drift.
    """
    import inspect

    helpers = make_repl_globals({})
    documented_calls = {
        # prompt.py "Data Access Patterns" + TRACKING_TOOL_PROMPT
        "get_accepted_tracking_dataset": [(("video.mp4",), {}), ((), {"video": "video.mp4"})],
        "select_tracking_datasets": [(("video.mp4",), {}), ((), {"video": "video.mp4"})],
        "accept_tracking_dataset": [(({"id": "x"},), {})],
        "load_pointing_points_for_video": [(("video.mp4",), {})],
        "load_pointing_mask": [(("label",), {})],
        "get_pointing_point": [(("label",), {})],
        "find_compatible_derived_artifact": [
            ((), {"artifact_type": "t", "scope": "s", "depends_on": {}, "parameters": {}}),
        ],
        "register_derived_artifact": [
            (("stable_id",), {"paths": [], "depends_on": {}, "parameters": {}, "qa_status": "PASS"}),
        ],
        "publish_result": [
            (("title",), {"result_id": "r1", "depends_on": {}, "parameters": {}}),
        ],
        # core/agent_context.py loader guidance
        "load_tracking_dataset": [((), {"video": "video.mp4"})],
        "resolve_tracking_label": [(({}, "nose"), {})],
    }
    for name, shapes in documented_calls.items():
        assert name in helpers, f"documented REPL helper {name!r} is missing from make_repl_globals"
        signature = inspect.signature(helpers[name])
        for args, kwargs in shapes:
            try:
                signature.bind(*args, **kwargs)
            except TypeError as exc:
                raise AssertionError(
                    f"{name} rejects the documented call shape args={args} kwargs={kwargs}: {exc}"
                ) from exc


def test_get_accepted_and_select_tracking_datasets_accept_video_keyword():
    sdk = AnalysisSDK({})
    assert sdk.get_accepted_tracking_dataset(video="missing.mp4") is None
    assert sdk.get_accepted_tracking_dataset("missing.mp4") is None
    with pytest.raises(KeyError):
        sdk.select_tracking_datasets(video="missing.mp4")
    with pytest.raises(KeyError):
        sdk.select_tracking_datasets(video_names="missing.mp4")


def test_saved_analysis_method_is_reusable_inspectable_and_not_executed(tmp_path):
    from pathlib import Path

    from core.analysis_sdk import AnalysisSDK, make_repl_globals
    from core.discovery import _analysis_task_prompt, _bind_resolved_input_contracts

    data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(data)
    table = tmp_path / "features.csv"
    table.write_text("animal,value\na,2\n")
    sdk.register_derived_artifact("features", paths={"table": str(table)}, columns=["animal", "value"])
    source = "raise RuntimeError('must not execute during registration')\ndef analyze(data):\n    return data.mean()\n"
    record = sdk.save_analysis_method(
        "primary", source, input_artifact_ids=["features"], parameters={"seed": 13}
    )
    assert Path(record["paths"]["method"]).read_text() == source
    assert record["extra"]["entry_point"] == "analyze"
    assert make_repl_globals(data)["save_analysis_method"]
    assert (
        sdk.save_analysis_method("primary", source, input_artifact_ids=["features"], parameters={"seed": 13})[
            "id"
        ]
        == record["id"]
    )
    changed = sdk.save_analysis_method("primary", source + "# revision\n", input_artifact_ids=["features"])
    assert changed["id"] != record["id"]
    task = {"input_contracts": [{"artifact_id": "features"}]}
    assert _bind_resolved_input_contracts(task, data) == []
    assert record["paths"]["method"] in _analysis_task_prompt(task, {}, [], timeout_s=60)
    with pytest.raises(ValueError, match="must define"):
        sdk.save_analysis_method("bad", "x = 1\n")
