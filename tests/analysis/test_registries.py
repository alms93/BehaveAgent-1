"""Registered artifacts, geometry and tracking datasets."""

import json

import cv2
import numpy as np
import pytest

# Derived artifacts


def test_register_derived_artifact_persists_generic_manifest_and_repl_helpers(tmp_path):
    from core.analysis_sdk import AnalysisSDK, make_repl_globals

    table_path = tmp_path / "features.parquet"
    qa_path = tmp_path / "features_qa.png"
    table_path.write_text("table placeholder", encoding="utf-8")
    cv2.imwrite(str(qa_path), np.zeros((8, 8, 3), dtype=np.uint8))
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    sdk = AnalysisSDK(analysis_data)
    record = sdk.register_derived_artifact(
        "mouse4_speed_contact_features_v1",
        title="Framewise speed and object contact features",
        artifact_type="framewise_table",
        scope={"video": "Mouse_4_condition_A.mp4", "assay": "open_field_object"},
        paths={"table": str(table_path), "qa_plot": str(qa_path)},
        depends_on={
            "tracking": "mouse4_filtered",
            "geometry": "mouse4_arena",
            "behavior_rules": ["object_investigation_v1"],
        },
        parameters={"contact_distance_px": 20},
        columns=["frame", "time_s", "speed_px_s", "near_object"],
        qa_status="usable",
        summary={"rows": 1200, "reusable": True},
    )

    assert record["id"] == "mouse4_speed_contact_features_v1"
    assert record["artifact_type"] == "framewise_table"
    assert record["status"] == "accepted"
    assert record["qa_status"] == "usable"
    assert record["depends_on"]["tracking"] == "mouse4_filtered"
    assert "mouse4_speed_contact_features_v1" in analysis_data["analysis_context"]["derived_artifacts"]

    manifest_path = (
        tmp_path / "long_term_memory" / "derived" / "registry" / "mouse4_speed_contact_features_v1.json"
    )
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["paths"]["table"] == str(table_path)
    assert manifest["columns"] == ["frame", "time_s", "speed_px_s", "near_object"]

    globals_map = make_repl_globals(analysis_data)
    assert callable(globals_map["register_derived_artifact"])
    loaded = globals_map["get_derived_artifact"]("mouse4_speed_contact")
    assert loaded["qa_status"] == "usable"
    assert loaded["paths"]["table"] == str(table_path)
    assert loaded["parameters"]["contact_distance_px"] == 20
    assert globals_map["list_data"]()["derived_artifacts"] == ["mouse4_speed_contact_features_v1"]

    ledger_items = AnalysisSDK(analysis_data).list_artifacts(kind="derived_artifact")
    assert {item["key"] for item in ledger_items} == {"table", "qa_plot"}
    assert all(item["derived_artifact_id"] == "mouse4_speed_contact_features_v1" for item in ledger_items)


def test_register_derived_artifact_accepts_manifest_dictionary_without_losing_fields(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    metrics_path = tmp_path / "metrics.json"
    report_path = tmp_path / "report.png"
    metrics_path.write_text("{}", encoding="utf-8")
    cv2.imwrite(str(report_path), np.zeros((8, 8, 3), dtype=np.uint8))
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    record = AnalysisSDK(analysis_data).register_derived_artifact(
        {
            "artifact_type": "analysis_report",
            "label": "Novel object exploration final report",
            "paths": [str(metrics_path), str(report_path)],
            "depends_on": [
                {"id": "accepted_tracking_v1"},
                {"pointing_masks": ["left_object", "right_object"]},
            ],
            "parameters": {"distance_threshold_px": 12.0},
            "status": "ready",
            "qa": {
                "tracking": "PASS",
                "threshold_robustness": "PARTIAL: conclusion stable; totals vary",
            },
        }
    )

    assert record["id"] == "novel_object_exploration_final_report"
    assert record["title"] == "Novel object exploration final report"
    assert record["artifact_type"] == "analysis_report"
    assert record["status"] == "ready"
    assert record["qa_status"] == "PARTIAL"

    manifest_path = (
        tmp_path / "long_term_memory" / "derived" / "registry" / "novel_object_exploration_final_report.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["paths"] == {
        "path_0": str(metrics_path),
        "path_1": str(report_path),
    }
    assert manifest["depends_on"][0]["id"] == "accepted_tracking_v1"
    assert manifest["parameters"]["distance_threshold_px"] == 12.0
    assert manifest["qa"]["tracking"] == "PASS"
    assert manifest["qa_status"] == "PARTIAL"


def test_register_derived_artifact_rejects_invalid_identifier_type(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    try:
        AnalysisSDK(analysis_data).register_derived_artifact(["not", "a", "manifest"])
    except TypeError as exc:
        assert "non-empty string or a manifest dictionary" in str(exc)
    else:
        raise AssertionError("invalid artifact identifier should be rejected")


def test_registration_failure_capture_is_scoped_and_preserves_exception(tmp_path):
    from core.derived_artifact_registry import (
        capture_registration_failures,
        register_derived_artifact,
    )

    data = {"experiment_root": str(tmp_path)}
    outer, inner = {}, {}
    with capture_registration_failures(outer):
        with capture_registration_failures(inner):
            with pytest.raises(ValueError, match="path is a directory"):
                register_derived_artifact(data, "inner", paths=".")
        with pytest.raises(ValueError, match="path is a directory"):
            register_derived_artifact(data, "outer", paths=".")
    with pytest.raises(ValueError, match="path is a directory"):
        register_derived_artifact(data, "outside", paths=".")
    assert set(outer) == {"outer"}
    assert set(inner) == {"inner"}


def test_register_derived_artifact_rejects_but_preserves_caller_owned_zero_page_pdf(tmp_path):
    from PyPDF2 import PdfWriter

    from core.analysis_sdk import AnalysisSDK

    report_path = tmp_path / "empty_report.pdf"
    with report_path.open("wb") as handle:
        PdfWriter().write(handle)
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    with pytest.raises(ValueError, match="zero pages"):
        AnalysisSDK(analysis_data).register_derived_artifact(
            "empty_report",
            paths={"pdf": str(report_path)},
        )

    assert report_path.exists()
    assert not (tmp_path / "long_term_memory" / "derived" / "registry" / "empty_report.json").exists()


def test_register_derived_artifact_flattens_path_lists_for_qa_matching(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    first = tmp_path / "preview_1.png"
    second = tmp_path / "preview_2.png"
    cv2.imwrite(str(first), np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(second), np.zeros((8, 8, 3), dtype=np.uint8))
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    AnalysisSDK(analysis_data).register_derived_artifact(
        "preview_bundle",
        paths={"preview_pngs": [str(first), str(second)]},
    )

    manifest = json.loads(
        (tmp_path / "long_term_memory" / "derived" / "registry" / "preview_bundle.json").read_text()
    )
    assert manifest["paths"] == {
        "preview_pngs_0": str(first),
        "preview_pngs_1": str(second),
    }


def test_register_derived_artifact_resolves_relative_paths_from_experiment_root(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    table = tmp_path / "derived_artifacts" / "result.csv"
    table.parent.mkdir(parents=True)
    table.write_text("value\n1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    record = AnalysisSDK(analysis_data).register_derived_artifact(
        "relative_result",
        paths={"table": "derived_artifacts/result.csv"},
    )

    assert record["paths"]["table"] == str(table)
    assert AnalysisSDK(analysis_data).get_derived_artifact("relative_result")["paths"]["table"] == str(table)


def test_find_compatible_derived_artifact_requires_exact_inputs_and_parameters(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    table = tmp_path / "framewise.csv"
    table.write_text("frame,value\n0,1\n", encoding="utf-8")
    sdk = AnalysisSDK({"experiment_root": str(tmp_path), "analysis_context": {}})
    sdk.register_derived_artifact(
        "framewise_interactions_v1",
        artifact_type="framewise_classifications",
        scope={"video": "mouse.mp4"},
        paths={"table": str(table)},
        depends_on={"tracking": "tracking-v1", "geometry": "roi-v1"},
        parameters={"distance_px": 10, "bridge_frames": 1},
        qa_status="PASS",
    )

    compatible = sdk.find_compatible_derived_artifact(
        artifact_type="framewise_classifications",
        scope={"video": "mouse.mp4"},
        depends_on={"geometry": "roi-v1", "tracking": "tracking-v1"},
        parameters={"bridge_frames": 1, "distance_px": 10},
        require_qa=True,
    )
    incompatible = sdk.find_compatible_derived_artifact(
        artifact_type="framewise_classifications",
        scope={"video": "mouse.mp4"},
        depends_on={"geometry": "roi-v1", "tracking": "tracking-v1"},
        parameters={"bridge_frames": 1, "distance_px": 12},
        require_qa=True,
    )

    assert compatible["id"] == "framewise_interactions_v1"
    assert incompatible is None


def test_derived_artifact_integrity_reports_missing_registered_dependency(tmp_path):
    from core.analysis_sdk import AnalysisSDK
    from core.derived_artifact_registry import derived_artifact_validation_issues

    table = tmp_path / "summary.csv"
    table.write_text("metric,value\ntime,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    AnalysisSDK(analysis_data).register_derived_artifact(
        "orphan_summary",
        artifact_type="summary_table",
        paths={"table": str(table)},
        depends_on={"tracking": "missing-tracking"},
    )

    issues = derived_artifact_validation_issues(analysis_data)

    assert issues == [
        {
            "artifact_id": "orphan_summary",
            "type": "missing_dependency",
            "dependency_type": "tracking",
            "dependency": "missing-tracking",
            "message": "tracking dependency 'missing-tracking' is not registered",
        }
    ]
    assert (
        derived_artifact_validation_issues(
            analysis_data,
            artifact_ids={"orphan_summary"},
        )
        == issues
    )
    assert (
        derived_artifact_validation_issues(
            analysis_data,
            artifact_ids=set(),
        )
        == []
    )


def test_failed_review_preserves_original_inputs_and_primary_results(tmp_path):
    from core.analysis_sdk import AnalysisSDK
    from core.derived_artifact_registry import apply_visual_qa_to_derived_artifacts

    data = {"experiment_root": str(tmp_path)}
    paths = {
        "video": tmp_path / "videos" / "trial.avi",
        "data": tmp_path / "data" / "acquisition.set",
        "coordinates": tmp_path / "long_term_memory" / "coordinates" / "trial" / "raw.npy",
        "masks": tmp_path / "long_term_memory" / "masks" / "mask.npy",
        "report": tmp_path / "derived_artifacts" / "report" / "fig.png",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(paths["video"]), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32))
    try:
        assert writer.isOpened()
        writer.write(frame)
    finally:
        writer.release()
    paths["data"].write_bytes(b"acquisition")
    np.save(paths["coordinates"], np.zeros((1, 2)))
    np.save(paths["masks"], frame[:, :, 0])
    assert cv2.imwrite(str(paths["report"]), frame)
    original = {path: path.read_bytes() for path in paths.values()}
    AnalysisSDK(data).register_derived_artifact(
        "primary_inputs", paths={name: str(path) for name, path in paths.items()}
    )
    result = apply_visual_qa_to_derived_artifacts(
        data, inspected_paths=[str(path) for path in paths.values()], qa_status="FAIL"
    )
    assert result["blocked"] == ["primary_inputs"]
    assert result["deleted"] == []
    assert {path: path.read_bytes() for path in original} == original


def test_visual_qa_fail_blocks_but_preserves_registered_derived_artifact_bundle(tmp_path):
    from core.analysis_sdk import AnalysisSDK
    from core.derived_artifact_registry import (
        apply_visual_qa_to_derived_artifacts,
        find_cached_visual_qa,
    )

    preview = tmp_path / "preview.png"
    metrics = tmp_path / "metrics.json"
    cv2.imwrite(str(preview), np.zeros((8, 8, 3), dtype=np.uint8))
    metrics.write_text("{}", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    AnalysisSDK(analysis_data).register_derived_artifact(
        "failed_bundle",
        paths={"preview": str(preview), "metrics": str(metrics)},
    )

    result = apply_visual_qa_to_derived_artifacts(
        analysis_data,
        inspected_paths=[str(preview)],
        qa_status="FAIL",
        details={"analysis_goal": "qa_plot", "failure_mode": "wrong_object"},
    )

    assert result["deleted"] == []
    assert result["blocked"] == ["failed_bundle"]
    assert preview.exists()
    assert metrics.exists()
    record = AnalysisSDK(analysis_data).get_derived_artifact("failed_bundle")
    assert record["status"] == "blocked"
    assert record["qa_status"] == "FAIL"
    assert record["qa"]["history"][0]["artifact_fingerprints"][0]["sha256"]
    cached = find_cached_visual_qa(
        analysis_data,
        inspected_paths=[str(preview)],
        analysis_goal="qa_plot",
    )
    assert cached["artifact_id"] == "failed_bundle"
    assert cached["qa_status"] == "FAIL"


def test_agent_context_surfaces_derived_artifact_without_large_details_after_compaction(tmp_path):
    from core.agent_context import build_agent_context_prompt
    from core.analysis_sdk import AnalysisSDK
    from core.state_utils import compact_analysis_data_inplace

    table_path = tmp_path / "large_framewise_table.csv"
    table_path.write_text("frame,speed\n0,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    AnalysisSDK(analysis_data).register_derived_artifact(
        "mouse4_arbitrary_agent_feature_v1",
        title="Arbitrary agent feature cache",
        artifact_type="custom_framewise_features",
        scope={"video": "Mouse_4_condition_A.mp4"},
        paths={"table": str(table_path)},
        depends_on={"tracking": "mouse4_filtered", "geometry": "mouse4_arena"},
        parameters={"long_parameter_blob": "x" * 500},
        columns=[f"feature_{idx}" for idx in range(50)],
        qa_status="partial_usable",
        summary={"key_metric": 0.42},
    )

    compact_analysis_data_inplace(analysis_data)
    prompt = build_agent_context_prompt(analysis_data, messages=[])

    assert "Derived artifact available" in prompt
    assert "mouse4_arbitrary_agent_feature_v1" in prompt
    assert "custom_framewise_features" in prompt
    assert "QA=partial_usable" in prompt
    assert "tracking=mouse4_filtered" in prompt
    assert str(table_path) not in prompt
    assert "long_parameter_blob" not in prompt
    assert "feature_49" not in prompt


def test_new_protocol_revision_supersedes_old_and_definitions_bind_qa_passed_v2(
    tmp_path,
):
    from core.derived_artifact_registry import (
        get_derived_artifact,
        register_derived_artifact,
    )
    from core.discovery_contracts import bind_definition_provenance

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    protocol_v1 = tmp_path / "opportunity_protocol_v1.json"
    protocol_v2 = tmp_path / "opportunity_protocol_v2.json"
    protocol_v1.write_text(
        json.dumps({"transforms": ["rotation_90"], "eligibility": "full_mask_inside"}),
        encoding="utf-8",
    )
    protocol_v2.write_text(
        json.dumps({"transforms": ["translate_n", "translate_s"], "eligibility": "valid_pixels"}),
        encoding="utf-8",
    )
    register_derived_artifact(
        analysis_data,
        "opportunity_protocol_v1",
        artifact_type="analysis_protocol",
        paths={"protocol": str(protocol_v1)},
        qa_status="PASS",
    )
    register_derived_artifact(
        analysis_data,
        "opportunity_protocol_v2",
        artifact_type="analysis_protocol",
        paths={"protocol": str(protocol_v2)},
        qa_status="PASS",
    )

    assert get_derived_artifact(analysis_data, "opportunity_protocol_v1")["status"] == "superseded"
    definitions, warnings = bind_definition_provenance(
        [
            {
                "term": "opportunity-adjusted occupancy",
                "definition": "Compile the accepted opportunity protocol.",
                "hypothesis_ids": ["h05"],
                "source_artifact_ids": [
                    "opportunity_protocol_v1",
                    "opportunity_protocol_v2",
                ],
                "exact_protocol_reuse": True,
                "applicability_required": False,
            }
        ],
        analysis_data=analysis_data,
        hypotheses=[
            {
                "id": "h05",
                "origin_observation_ids": ["o12"],
            }
        ],
        observations=[
            {
                "id": "o12",
                "artifact_ids": [
                    "opportunity_protocol_v1",
                    "opportunity_protocol_v2",
                ],
            }
        ],
    )

    assert warnings == []
    assert definitions[0]["canonical_protocol_artifact_id"] == ("opportunity_protocol_v2")
    assert definitions[0]["canonical_protocol_payload"]["transforms"] == [
        "translate_n",
        "translate_s",
    ]
    assert definitions[0]["protocol_binding"] == "exact"


def test_science_critical_partial_qa_is_never_reusable(tmp_path):
    from core.derived_artifact_registry import (
        derived_artifact_is_reusable,
        find_compatible_derived_artifact,
        register_derived_artifact,
    )

    table = tmp_path / "partial.csv"
    table.write_text("animal_id,value\na,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    record = register_derived_artifact(
        analysis_data,
        "critical_partial_v1",
        artifact_type="animal_summary",
        paths={"table": str(table)},
        qa_status="PARTIAL",
        qa_impact="science_critical",
    )

    assert derived_artifact_is_reusable(record) is False
    assert (
        find_compatible_derived_artifact(
            analysis_data,
            artifact_type="animal_summary",
        )
        is None
    )


def test_composite_complete_blocked_status_fails_closed_without_rewriting_api_status(
    tmp_path,
):
    from core.derived_artifact_registry import (
        derived_artifact_is_reusable,
        register_derived_artifact,
    )

    table = tmp_path / "blocked.csv"
    table.write_text("animal_id,value\na,1\n", encoding="utf-8")
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    record = register_derived_artifact(
        analysis_data,
        "blocked_input_result",
        artifact_type="animal_summary",
        paths={"table": str(table)},
        status="complete_blocked_input",
    )

    assert record["status"] == "complete_blocked_input"
    assert derived_artifact_is_reusable(record) is False


def test_explicit_extra_metadata_has_canonical_provenance(tmp_path):
    from core.derived_artifact_registry import register_derived_artifact
    from core.discovery_contracts import _record_definition_hashes

    data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    table = tmp_path / "features.csv"
    table.write_text("unit,value\na,1\n")
    record = register_derived_artifact(
        data, "features", paths={"table": str(table)}, extra={"definition_hash": "frozen-v1"}
    )
    assert record["extra"] == {"definition_hash": "frozen-v1"}
    assert _record_definition_hashes(record) == {"frozen-v1"}
    assert _record_definition_hashes({"extra": {"extra": {"definition_hash": "old-v1"}}}) == {"old-v1"}
    assert (
        _record_definition_hashes(
            {"parameters": {"definition_hash": "v2"}, "extra": {"definition_hash": "v1"}}
        )
        == set()
    )
    assert (
        _record_definition_hashes({"extra": {"definition_hash": "v2", "extra": {"definition_hash": "v1"}}})
        == set()
    )


def test_cached_visual_review_requires_the_same_complete_ordered_batch(tmp_path):
    from core.analysis_sdk import AnalysisSDK
    from core.derived_artifact_registry import apply_visual_qa_to_derived_artifacts, find_cached_visual_qa

    data = {"experiment_root": str(tmp_path)}
    sdk = AnalysisSDK(data)
    paths = []
    for name in ("left", "right"):
        image = tmp_path / f"{name}.png"
        assert cv2.imwrite(str(image), np.full((16, 16, 3), len(paths), dtype=np.uint8))
        paths.append(str(image))
        sdk.register_derived_artifact(name, paths={"image": str(image)})
    apply_visual_qa_to_derived_artifacts(
        data,
        inspected_paths=paths,
        qa_status="PASS",
        details={"analysis_goal": "qa_plot", "result_excerpt": "Image 2 matches image 1."},
    )

    def cached(images):
        return find_cached_visual_qa(data, inspected_paths=images, analysis_goal="qa_plot")

    assert cached(paths[:1]) is None
    assert cached(paths[::-1]) is None
    assert cached(paths)["qa_status"] == "PASS"
    assert cached([*paths, str(tmp_path / "missing.png")]) is None
    (tmp_path / "right.png").write_text("revised", encoding="utf-8")
    assert cached(paths) is None


# Accepted geometry


def test_accept_geometry_stores_canonical_record_and_json(tmp_path):
    from core.analysis_sdk import AnalysisSDK, make_repl_globals

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)

    record = sdk.accept_geometry(
        "mouse4_arena",
        kind="arena_corners",
        video_path="Mouse_4_condition_A.mp4",
        frame_index=100,
        points_px={
            "upper_left": [51, 39],
            "upper_right": [614, 38],
            "lower_right": [615, 472],
            "lower_left": [50, 473],
        },
        qa_status="partial_usable",
        notes=["upper-left slightly inward; rectangle regularized from corner points"],
        source_metadata_path="long_term_memory/pointing/run_metadata.json",
        source_overlay_path="long_term_memory/pointing/run_overlay.png",
    )

    assert record["id"] == "mouse4_arena"
    assert record["status"] == "accepted"
    assert record["bounds_px"] == {"left": 50, "right": 615, "top": 38, "bottom": 473}
    stored = analysis_data["analysis_context"]["accepted_geometries"]["mouse4_arena"]
    assert stored["qa_status"] == "partial_usable"

    geometry_path = tmp_path / "long_term_memory" / "geometry" / "mouse4_arena.json"
    assert geometry_path.exists()
    assert json.loads(geometry_path.read_text())["source_overlay_path"].endswith("run_overlay.png")

    globals_map = make_repl_globals(analysis_data)
    assert callable(globals_map["accept_geometry"])
    assert globals_map["get_accepted_geometry"]("mouse4_arena")["bounds_px"]["right"] == 615


def test_accepted_region_geometry_hydrates_and_loads_mask_without_expanding_state(tmp_path):
    from core.analysis_sdk import AnalysisSDK, make_repl_globals
    from core.mask_store import save_mask_h5d

    mask = np.zeros((24, 30), dtype=np.uint8)
    mask[8:15, 11:19] = 1
    mask_path = save_mask_h5d(tmp_path / "object_mask.h5d", masks=mask)
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)

    sdk.accept_geometry(
        "trial_1__region__novel_object",
        kind="region_mask",
        video_path="trial_1.mp4",
        bounds_px={"left": 11, "right": 18, "top": 8, "bottom": 14},
        scope={"video": "trial_1.mp4", "labels": ["novel_object"]},
        qa_status="PASS",
        mask_h5d=mask_path,
    )

    compact = analysis_data["analysis_context"]["accepted_geometries"]["trial_1__region__novel_object"]
    assert "extra" not in compact

    hydrated = sdk.get_accepted_geometry("trial_1__region__novel_object")
    assert hydrated["extra"]["mask_h5d"] == mask_path
    assert sdk.list_accepted_geometries()[0]["extra"]["mask_h5d"] == mask_path

    loaded = make_repl_globals(analysis_data)["load_pointing_mask"]("trial_1__region__novel_object")
    assert loaded["path"] == mask_path
    assert loaded["artifact"]["kind"] == "accepted_geometry_mask"
    assert loaded["accepted_geometry"]["id"] == "trial_1__region__novel_object"
    assert np.array_equal(loaded["mask"], mask)


def test_accepted_mask_label_requires_video_when_reused_across_videos(tmp_path):
    from core.analysis_sdk import AnalysisSDK
    from core.mask_store import save_mask_h5d

    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}
    sdk = AnalysisSDK(analysis_data)
    expected = {}
    for index in (1, 2):
        mask = np.zeros((12, 16), dtype=np.uint8)
        mask[index : index + 3, 4:8] = 1
        mask_path = save_mask_h5d(tmp_path / f"object_{index}.h5d", masks=mask)
        expected[index] = mask
        sdk.accept_geometry(
            f"trial_{index}__region__novel_object",
            kind="region_mask",
            video_path=f"trial_{index}.mp4",
            scope={"video": f"trial_{index}.mp4", "labels": ["novel_object"]},
            qa_status="PASS",
            mask_h5d=mask_path,
        )

    with pytest.raises(ValueError, match="label plus video_path"):
        sdk.load_pointing_mask("novel_object")

    loaded = sdk.load_pointing_mask("novel_object", video_path="trial_2.mp4")
    assert loaded["accepted_geometry"]["id"] == "trial_2__region__novel_object"
    assert np.array_equal(loaded["mask"], expected[2])


def test_agent_context_surfaces_accepted_geometry_reuse_rule(tmp_path):
    from core.agent_context import build_agent_context_prompt
    from core.analysis_sdk import AnalysisSDK

    analysis_data = {
        "experiment_root": str(tmp_path),
        "video_path": "Mouse_4_condition_A.mp4",
        "analysis_context": {},
    }
    AnalysisSDK(analysis_data).accept_geometry(
        "mouse4_arena",
        video_path="Mouse_4_condition_A.mp4",
        bounds_px={"left": 50, "right": 615, "top": 38, "bottom": 473},
        qa_status="partial_usable",
    )

    prompt = build_agent_context_prompt(analysis_data, messages=[])

    assert "Accepted geometry available" in prompt
    assert "mouse4_arena" in prompt
    assert "bounds_px=(50,38)-(615,473)" in prompt
    assert "Reuse it; do not rerun pointing unless the user asks to refine." in prompt


def test_accept_geometry_requires_explicit_usable_qa(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    sdk = AnalysisSDK({"experiment_root": str(tmp_path), "analysis_context": {}})

    with pytest.raises(ValueError, match="explicit visual-QA"):
        sdk.accept_geometry(
            "unreviewed_arena",
            bounds_px={"left": 0, "right": 10, "top": 0, "bottom": 10},
        )
    with pytest.raises(ValueError, match="cannot become canonical geometry"):
        sdk.accept_geometry(
            "failed_arena",
            bounds_px={"left": 0, "right": 10, "top": 0, "bottom": 10},
            qa_status="FAIL",
        )


def test_reviewed_corner_metadata_is_automatically_promoted_per_video(tmp_path):
    from core.geometry_registry import promote_reviewed_pointing_metadata

    video = tmp_path / "videos" / "mouse_01.mp4"
    metadata_path = tmp_path / "long_term_memory" / "pointing" / "corners_metadata.json"
    metadata_path.parent.mkdir(parents=True)
    labels = ["inner_top_left", "inner_top_right", "inner_bottom_right", "inner_bottom_left"]
    points = [[10, 12], [90, 11], [91, 88], [9, 89]]
    metadata = {
        "media": {"source_path": str(video), "frame_index": 100},
        "targets": [
            {
                "label": label,
                "description": label.replace("_", " ") + " arena corner",
                "x_px": xy[0],
                "y_px": xy[1],
                "missing": False,
                "usable": True,
                "qa_status": "PASS",
            }
            for label, xy in zip(labels, points)
        ],
        "point_qa": {"status": "PASS", "usable": True, "labels": labels},
        "artifacts": {"points_overlay": str(tmp_path / "corners.png")},
    }
    metadata_path.write_text(json.dumps(metadata))
    analysis_data = {"experiment_root": str(tmp_path), "analysis_context": {}}

    promoted = promote_reviewed_pointing_metadata(analysis_data, metadata_path)

    assert len(promoted) == 1
    assert promoted[0]["kind"] == "arena_corners"
    assert promoted[0]["video"] == "mouse_01.mp4"
    assert promoted[0]["points_px"]["inner_bottom_right"] == [91.0, 88.0]
    assert promoted[0]["scope"]["labels"] == labels


def test_interrupted_geometry_update_preserves_the_accepted_record(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from core.geometry_registry import accept_geometry, get_accepted_geometry

    data = {"experiment_root": str(tmp_path)}
    saved = accept_geometry(data, "zone", qa_status="PASS", points_px={"A": [1, 2]})
    path = Path(saved["record_path"])
    original = path.read_bytes()

    def fail_replace(src, dest):
        raise OSError("interrupted update")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted update"):
        accept_geometry(data, "zone", qa_status="PASS", points_px={"A": [8, 9]})
    assert path.read_bytes() == original
    assert get_accepted_geometry(data, "zone") == json.loads(original)
    assert data["analysis_context"]["accepted_geometries"]["zone"] == saved
    assert not list(path.parent.glob("*.tmp"))


# Accepted tracking datasets


def test_accept_tracking_dataset_stores_compact_record_and_loads_canonical_choice(tmp_path):
    from core.analysis_sdk import AnalysisSDK, make_repl_globals

    raw_path = tmp_path / "mouse_raw.npy"
    filtered_path = tmp_path / "mouse_filtered.npy"
    np.save(raw_path, np.zeros((3, 2), dtype=np.float32))
    np.save(filtered_path, np.ones((3, 2), dtype=np.float32) * 5)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "datasets": {
                    "mouse_body_center": {
                        "id": "mouse_body_center",
                        "video_base": "mouse",
                        "labels": ["body_center"],
                        "n_frames": 3,
                        "fps": 30.0,
                        "coordinate_paths": {
                            "raw": str(raw_path),
                            "filtered": str(filtered_path),
                        },
                        "filter_summary_path": str(tmp_path / "filter_summary.json"),
                        "filters_applied": ["median"],
                        "filter_parameters": {"median": {"window_size": 3}},
                        "tracking_mode": "model_library_behaveagent_pose",
                        "dense_tracking": {
                            "method": "behaveagent_pose_model_library",
                            "reused_model": True,
                            "model_card_id": "saved-model-a",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    analysis_data = {
        "experiment_root": str(tmp_path),
        "video_path": "mouse.mp4",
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
                    "metadata_path": str(metadata_path),
                    "fps": 30.0,
                    "total_frames": 3,
                }
            }
        },
        "analysis_context": {},
    }

    sdk = AnalysisSDK(analysis_data)
    record = sdk.accept_tracking_dataset(video="mouse.mp4", coordinate_key="filtered")
    loaded = sdk.load_tracking_dataset()

    assert record["id"] == "mouse_filtered"
    assert record["accepted_tracking_dataset_id"] == "tracking_coordinates:mouse.mp4:filtered"
    assert record["coordinate_key"] == "filtered"
    assert record["raw_path"] == str(raw_path)
    assert record["filtered_path"] == str(filtered_path)
    assert record["filters_applied"] == ["median"]
    assert record["filter_parameters"] == {"median": {"window_size": 3}}
    assert record["labels"] == ["body_center"]
    assert record["lineage"] == {
        "tracking_mode": "model_library_behaveagent_pose",
        "method": "behaveagent_pose_model_library",
        "reused_model": True,
        "model_card_id": "saved-model-a",
    }
    assert "mouse_filtered" in analysis_data["analysis_context"]["accepted_tracking_datasets"]
    assert (tmp_path / "long_term_memory" / "coordinates" / "accepted" / "mouse_filtered.json").exists()

    assert loaded["id"] == "tracking_coordinates:mouse.mp4:filtered"
    assert loaded["coordinate_key"] == "filtered"
    assert loaded["path"] == str(filtered_path)
    assert "coords_raw" not in loaded
    assert "artifact" not in loaded
    assert np.array_equal(loaded["coords_flat"], np.ones((3, 2), dtype=np.float32) * 5)

    globals_map = make_repl_globals(analysis_data)
    assert callable(globals_map["accept_tracking_dataset"])
    assert globals_map["get_accepted_tracking_dataset"]("mouse.mp4")["coordinate_key"] == "filtered"

    # The disk record is authoritative even if compact conversational context
    # is stale or rebuilt in a later process.
    analysis_data["analysis_context"] = {}
    recovered = AnalysisSDK(analysis_data).get_accepted_tracking_dataset("mouse.mp4")
    assert recovered["coordinate_key"] == "filtered"
    assert recovered["lineage"]["model_card_id"] == "saved-model-a"


def test_tracking_loader_rejects_explicit_none_instead_of_substituting_singleton(tmp_path):
    from core.analysis_sdk import AnalysisSDK

    raw_path = tmp_path / "mouse_raw.npy"
    np.save(raw_path, np.zeros((3, 2), dtype=np.float32))
    analysis_data = {
        "video_path": "/tmp/mouse.mp4",
        "tracking_state": {
            "tracking_results": {
                "mouse.mp4": {
                    "id": "mouse_body_center",
                    "video_name": "mouse.mp4",
                    "video_path": "/tmp/mouse.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {"raw": str(raw_path)},
                    "fps": 30.0,
                }
            }
        },
        "analysis_context": {},
    }
    sdk = AnalysisSDK(analysis_data)
    sdk.accept_tracking_dataset(video="mouse.mp4", coordinate_key="raw")

    assert sdk.load_tracking_dataset()["video_name"] == "mouse.mp4"
    with pytest.raises(ValueError, match="resolved to None"):
        sdk.load_tracking_dataset(None)


def test_agent_context_surfaces_accepted_tracking_without_paths(tmp_path):
    from core.agent_context import build_agent_context_prompt
    from core.analysis_sdk import AnalysisSDK

    raw_path = tmp_path / "mouse_raw.npy"
    filtered_path = tmp_path / "mouse_filtered.npy"
    np.save(raw_path, np.zeros((2, 2), dtype=np.float32))
    np.save(filtered_path, np.ones((2, 2), dtype=np.float32))
    analysis_data = {
        "experiment_root": str(tmp_path),
        "video_path": "mouse.mp4",
        "tracking_state": {
            "tracking_results": {
                "mouse.mp4": {
                    "id": "mouse_body_center",
                    "video_name": "mouse.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {
                        "raw": str(raw_path),
                        "filtered": str(filtered_path),
                    },
                    "fps": 30.0,
                }
            }
        },
        "analysis_context": {},
    }
    AnalysisSDK(analysis_data).accept_tracking_dataset(video="mouse.mp4", coordinate_key="filtered")

    prompt = build_agent_context_prompt(analysis_data, messages=[])

    assert "1 accepted tracking dataset(s)" in prompt
    assert "1 coordinate schema(s)" in prompt
    assert "key=`filtered`" in prompt
    assert "mouse_filtered" in prompt
    assert (
        "Reuse the accepted selection; do not switch raw/filtered unless the user accepts a new dataset."
        in prompt
    )
    assert str(raw_path) not in prompt
    assert str(filtered_path) not in prompt


def test_repl_filtered_dataset_saver_promotes_filtered_dataset(tmp_path):
    from core.analysis_sdk import make_repl_globals

    coord_dir = tmp_path / "long_term_memory" / "coordinates" / "Video_A"
    coord_dir.mkdir(parents=True)
    tracking_id = "Video_A_body_center"
    raw_path = coord_dir / f"{tracking_id}_raw.npy"
    np.save(raw_path, np.array([[0.0, 0.0], [20.0, 20.0], [2.0, 2.0]], dtype=float))
    metadata_path = coord_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "datasets": {
                    tracking_id: {
                        "id": tracking_id,
                        "video_base": "Video_A",
                        "labels": ["body_center"],
                        "n_frames": 3,
                        "fps": 25.0,
                        "coordinate_paths": {"raw": str(raw_path)},
                        "metadata_path": str(metadata_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    analysis_data = {
        "experiment_root": str(tmp_path),
        "long_term_memory_dir": str(tmp_path / "long_term_memory"),
    }
    helpers = make_repl_globals(analysis_data)

    dataset = helpers["load_tracking_dataset"](coordinate_key="raw")
    result = helpers["apply_filters_to_tracking_dataset"](
        dataset,
        filters={"median": True},
        parameters={"median": {"window_size": 3}},
    )
    saved = helpers["save_filtered_tracking_dataset"](result)
    record = helpers["get_accepted_tracking_dataset"]("Video_A")

    assert saved["metadata_updated"] is True
    assert record["coordinate_key"] == "filtered"
    assert record["filtered_path"] == saved["filtered_path"]


def test_interrupted_tracking_update_preserves_the_accepted_record(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from core.tracking_dataset_registry import get_accepted_tracking_dataset, store_accepted_tracking_dataset

    data = {"experiment_root": str(tmp_path)}
    coords = tmp_path / "points.npy"
    np.save(coords, np.ones((2, 2)))
    fields = dict(video_name="trial", coordinate_key="center", path=str(coords))
    saved = store_accepted_tracking_dataset(data, accepted_tracking_dataset_id="original", **fields)
    path = Path(saved["record_path"])
    original = path.read_bytes()

    def fail_replace(src, dest):
        raise OSError("interrupted update")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted update"):
        store_accepted_tracking_dataset(data, accepted_tracking_dataset_id="updated", **fields)
    assert path.read_bytes() == original
    assert get_accepted_tracking_dataset(data, saved["id"]) == saved
    assert not list(path.parent.glob("*.tmp"))
