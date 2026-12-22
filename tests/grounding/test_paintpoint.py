"""Marker based keypoint grounding."""

from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from tools.interactive import paintpoint_grounder
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.paintpoint_grounder import PaintPointGrounder, detect_color_blobs


def _green_canvas(w: int, h: int) -> Image.Image:
    return Image.new("RGB", (int(w), int(h)), (0, 255, 0))


@pytest.mark.parametrize("shape", [(400, 1100), (600, 1600)])
def test_hybrid_local_crop_follows_landmark_not_subject_size(shape):
    grounder = PaintPointGrounder(api_key="x")
    frame = np.zeros((*shape, 3), dtype=np.uint8)
    annotation = {"point": [105, 271], "region": {"bbox": [101, 232, 159, 290]}}
    item = grounder._hybrid_group_refinement_crop_item(
        [frame],
        0,
        [annotation],
        refinement_frames_bgr=None,
        refinement_origins_xy=None,
    )
    assert 110 <= item["image_bgr"].shape[0] <= 140
    origin = np.array(item["source_origin_xy"])
    np.testing.assert_allclose(origin + item["image_bgr"].shape[0] / 2, [105, 271], atol=1)


def test_hybrid_local_crop_centers_on_base_of_elongated_support():
    grounder = PaintPointGrounder(api_key="x")
    frame = np.zeros((800, 1400, 3), dtype=np.uint8)
    annotation = {"point": [300, 300], "region": {"bbox": [290, 280, 790, 320]}}
    item = grounder._hybrid_group_refinement_crop_item(
        [frame],
        0,
        [annotation],
        refinement_frames_bgr=None,
        refinement_origins_xy=None,
    )
    assert item["image_bgr"].shape[0] < 350
    full = grounder._hybrid_group_refinement_crop_item(
        [frame],
        0,
        [annotation],
        refinement_frames_bgr=None,
        refinement_origins_xy=None,
        region_mode="full_target",
    )
    assert full["image_bgr"].shape[0] >= 500


def test_landmark_crop_does_not_follow_erroneous_whole_body_mask():
    grounder = PaintPointGrounder(api_key="x")
    frame = np.zeros((400, 1200, 3), dtype=np.uint8)
    annotation = {"point": [900, 250], "region": {"bbox": [0, 0, 1200, 400]}}
    item = grounder._hybrid_group_refinement_crop_item(
        [frame],
        0,
        [annotation],
        refinement_frames_bgr=None,
        refinement_origins_xy=None,
    )
    assert item["image_bgr"].shape[:2] == (300, 300)
    np.testing.assert_allclose(np.array(item["source_origin_xy"]) + 150, [900, 250], atol=1)


@pytest.mark.parametrize("size", [(978, 1050), (1482, 1080), (652, 350)])
@pytest.mark.parametrize("wrong_aspect", [False, True])
@pytest.mark.parametrize("image_size", [None, "1K"])
def test_generation_request_preserves_source_pixels_and_metadata(size, tmp_path, wrong_aspect, image_size):
    grounder = PaintPointGrounder(api_key="x")
    source = Image.new("RGB", size, (30, 70, 110))

    def generate_content(*, model, contents, config):
        request = Image.open(io.BytesIO(contents[1]))
        np.testing.assert_array_equal(np.asarray(request)[: size[1], : size[0]], np.asarray(source))
        if image_size:
            assert config.image_config.image_size == image_size
            aspect = config.image_config.aspect_ratio
        else:
            assert not hasattr(config, "image_config")
            aspect = paintpoint_grounder._pick_aspect_ratio(size[1], size[0])
        aw, ah = map(int, aspect.split(":"))
        assert request.width * ah == request.height * aw
        assert contents[0] == "Draw a landmark"
        buf = io.BytesIO()
        if wrong_aspect:
            request = Image.new("RGB", (400, 200))
        request.save(buf, format="PNG")
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text=None, inline_data=SimpleNamespace(data=buf.getvalue()))]
                    )
                )
            ]
        )

    grounder._gtypes = SimpleNamespace(
        Part=SimpleNamespace(from_bytes=lambda data, mime_type: data),
        ImageConfig=SimpleNamespace,
        GenerateContentConfig=SimpleNamespace,
    )
    grounder._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    if wrong_aspect:
        with pytest.raises(RuntimeError, match="aspect ratio"):
            grounder._edit(source, "Draw a landmark", image_size)
        return
    result = grounder._edit(source, "Draw a landmark", image_size)
    path = tmp_path / "output.png"
    grounder._save_generated_image(result, path)
    reopened = Image.open(path)
    recovered = grounder._crop_output_region(reopened, source.size, [0, 0, *source.size])
    np.testing.assert_array_equal(np.asarray(recovered), np.asarray(source))


def test_automatic_image_size_default_and_explicit_overrides(monkeypatch):
    monkeypatch.delenv("GEMINI_IMAGE_SIZE", raising=False)
    assert PaintPointGrounder(api_key="x").image_size is None
    monkeypatch.setenv("GEMINI_IMAGE_SIZE", "2K")
    assert PaintPointGrounder(api_key="x").image_size == "2K"
    assert PaintPointGrounder(api_key="x", image_size="auto").image_size is None
    assert PaintPointGrounder(api_key="x", image_size="1K").image_size == "1K"


@pytest.mark.parametrize("output_size", [(1024, 1024), (1376, 1376)])
def test_global_mapping_matches_pixel_center_transform_across_rounded_tiles(output_size):
    grounder = PaintPointGrounder(api_key="x")
    source_size = (978, 1050)
    record = {
        "tile_xywh": [326, 350, 326, 350],
        "image_placement_xywh": [329, 377, 320, 320],
        "source_shape_hw": [385, 385],
        "source_origin_xy": [100, 200],
        "source_frame_shape_hw": [1000, 1000],
        "scale_x": 320 / 385,
        "scale_y": 320 / 385,
    }
    output = Image.new("RGB", output_size)
    output.info["paintpoint_geometry"] = {"canvas_size": [1050, 1050]}
    # Independently chosen global generated pixels, crossing rounded tile edges.
    gx, gy = 500, 540
    draw = ImageDraw.Draw(output)
    draw.rectangle([(gx - 8, gy - 8), (gx + 8, gy + 8)], fill="white")
    draw.ellipse([(gx - 3, gy - 3), (gx + 3, gy + 3)], fill="red")
    item = grounder._extract_hybrid_annotations(
        output, Image.new("RGB", source_size), [record], require_linked_region=True
    )[0]
    expected = [
        100 + ((gx + 0.5) * 1050 / output.width - 329) * 385 / 320 - 0.5,
        200 + ((gy + 0.5) * 1050 / output.height - 377) * 385 / 320 - 0.5,
    ]
    assert item["valid"]
    np.testing.assert_allclose(item["point"], expected, atol=1e-4)
    x, y = np.rint(item["point"]).astype(int)
    # Mask uses the same transform as the dot, including its overwritten hole.
    ys, xs = np.nonzero(item["region"]["mask"])
    assert xs.min() <= x <= xs.max() and ys.min() <= y <= ys.max()


def test_landmark_refinement_rejects_body_mask_despite_unchanged_point():
    def annotation(bounds):
        x1, y1, x2, y2 = bounds
        mask = np.zeros((200, 200), np.uint8)
        mask[y1:y2, x1:x2] = 1
        return {
            "point": [100, 100],
            "region": {
                "bbox": bounds,
                "mask": mask,
                "area": int(mask.sum()),
                "centroid": [100, 100],
            },
        }

    result = PaintPointGrounder._hybrid_refinement_validation(
        annotation([90, 90, 110, 110]),
        annotation([40, 40, 160, 160]),
        region_mode="landmark",
    )
    assert not result["accepted"]
    assert result["reason"] == "landmark_refinement_expanded_beyond_local_region"


def test_refinement_overlay_distinguishes_rejection_from_selected_coarse_point(tmp_path):
    grounder = PaintPointGrounder(api_key="x")
    grounder.set_stage_output_dir(tmp_path)
    source = Image.new("RGB", (200, 200))
    record = {
        "tile_xywh": [0, 0, 200, 200],
        "image_placement_xywh": [0, 0, 200, 200],
        "source_shape_hw": [200, 200],
        "scale_x": 1.0,
        "scale_y": 1.0,
    }
    grounder._save_hybrid_stage_artifacts(
        ["refinement"],
        "refined",
        montage=source,
        prompt="test",
        gemini_output=source,
        records=[record],
        annotations=[
            {
                "valid": True,
                "point": [120, 120],
                "region": None,
                "refinement_validation": {"accepted": False, "reason": "displaced"},
                "retained_coarse_point": [80, 80],
            }
        ],
        target="paw",
        target_label="paw",
        stage="refined_hybrid",
    )
    panel = json.loads((tmp_path / "refinement/summary.json").read_text())["panels"][0]
    assert panel["selection_status"] == "coarse_kept"
    assert panel["selected_point"] == [80, 80]
    assert panel["point"] == [120, 120]
    assert not panel["valid"]
    overlay = np.asarray(Image.open(tmp_path / "refinement/refined_overlay.png"))
    assert tuple(overlay[120, 120]) == (255, 150, 0)
    assert tuple(overlay[80, 80]) == (0, 220, 255)


def _draw_dot(img: Image.Image, x: float, y: float, rgb: tuple[int, int, int], r: int = 5) -> None:
    d = ImageDraw.Draw(img)
    d.ellipse([(x - r - 4, y - r - 4), (x + r + 4, y + r + 4)], fill=(255, 255, 255))
    d.ellipse([(x - r, y - r), (x + r, y + r)], fill=rgb)


def _draw_hybrid_mask_point(img: Image.Image, x: float, y: float) -> None:
    d = ImageDraw.Draw(img)
    d.rectangle([(x - 5, y - 5), (x + 5, y + 5)], fill=(255, 255, 255))
    d.ellipse([(x - 2, y - 2), (x + 2, y + 2)], fill=(255, 0, 0))


def _draw_panel_dots(
    img: Image.Image,
    *,
    tile_size: int,
    cols: int,
    colors: list[tuple[int, int, int]],
) -> Image.Image:
    colors = colors or [(255, 0, 0)]
    panel_count = max(1, (img.size[0] // tile_size) * (img.size[1] // tile_size))
    for panel_idx in range(panel_count):
        col = panel_idx % cols
        row = panel_idx // cols
        x0 = col * tile_size
        y0 = row * tile_size
        for color_idx, rgb in enumerate(colors):
            offset = 18 + color_idx * 18
            _draw_dot(img, x0 + offset, y0 + offset, rgb)
    return img


def _stage3_panel_origins(
    img: Image.Image,
    grounder: PaintPointGrounder,
) -> list[tuple[int, int]]:
    tile = int(grounder.refinement_montage_tile_size)
    border = max(2, int(round(tile * 0.01)))
    header = max(24, int(round(tile * 0.075)))
    cell_w = tile + (2 * border)
    cell_h = tile + header + (2 * border)
    cols = max(1, img.size[0] // cell_w)
    rows = max(1, img.size[1] // cell_h)
    return [
        (col * cell_w + border, row * cell_h + border + header) for row in range(rows) for col in range(cols)
    ]


def _draw_stage3_panel_dots(
    img: Image.Image,
    grounder: PaintPointGrounder,
    colors: list[tuple[int, int, int]],
) -> Image.Image:
    colors = colors or [(255, 0, 0)]
    center = float(grounder.refinement_montage_tile_size) / 2.0
    for x0, y0 in _stage3_panel_origins(img, grounder):
        for color_idx, rgb in enumerate(colors):
            delta = (color_idx - ((len(colors) - 1) / 2.0)) * 18.0
            x = x0 + center + delta
            y = y0 + center + delta
            if rgb == (255, 0, 0):
                _draw_hybrid_mask_point(img, x, y)
            else:
                _draw_dot(img, x, y, rgb)
    return img


def test_api_jobs_are_concurrent_even_when_environment_requests_one_worker(monkeypatch):
    monkeypatch.setenv("PAINTPOINT_BATCH_CONCURRENCY", "1")
    grounder = PaintPointGrounder(api_key="x")
    barrier = threading.Barrier(2)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def worker(job):
        with lock:
            thread_ids.add(threading.get_ident())
        barrier.wait(timeout=2.0)
        return job["value"] * 10

    completed = grounder._run_api_jobs(
        [{"value": value} for value in range(4)],
        worker,
    )

    assert grounder.batch_concurrency == 2
    assert [value for value, error in completed] == [0, 10, 20, 30]
    assert all(error is None for _value, error in completed)
    assert len(thread_ids) > 1


def test_simple_paintpoint_exports_are_removed():
    assert not hasattr(paintpoint_grounder, "POINT_PROMPT_TEMPLATE")
    assert not hasattr(paintpoint_grounder, "MULTI_POINT_PROMPT_TEMPLATE")
    assert not hasattr(paintpoint_grounder, "detect_red_dots")


def test_grounding_tracker_reads_seed_vl_model_when_constructed(monkeypatch):
    from tools.interactive import behaveagent_pose

    class FakePoseTracker:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setattr(behaveagent_pose, "BehaveAgentPoseTracker", FakePoseTracker)
    monkeypatch.setenv("SEED_VL_VERSION", "seed-vl-live-selection")

    tracker = GroundingTracking()

    assert tracker.model == "seed-vl-live-selection"


def test_clean_target_strips_pointing_prefixes():
    assert PaintPointGrounder._clean_target("Point to the nose.") == "nose"
    assert PaintPointGrounder._clean_target("the tail base") == "the tail base"
    assert PaintPointGrounder._clean_target("") == "the target"


def test_global_gemini_output_dump_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("PAINTPOINT_SAVE_GEMINI_OUTPUTS", "1")
    monkeypatch.setenv("PAINTPOINT_GEMINI_OUTPUT_DIR", str(tmp_path))
    grounder = PaintPointGrounder(api_key="x")

    assert not hasattr(grounder, "save_gemini_outputs")
    assert not hasattr(grounder, "gemini_output_dir")
    assert not hasattr(grounder, "_save_gemini_output")
    assert list(tmp_path.iterdir()) == []


def test_refinement_crop_defaults_to_fifteen_percent_width(monkeypatch):
    monkeypatch.delenv("PAINTPOINT_REFINEMENT_PAD_FRACTION", raising=False)

    grounder = PaintPointGrounder(api_key="x")

    assert grounder.refinement_pad_fraction == pytest.approx(0.075)
    assert grounder._refinement_pad_px((488, 496, 3)) == 38


def test_paintpoint_defaults_to_seed_twelve(monkeypatch):
    monkeypatch.delenv("GEMINI_IMAGE_SEED", raising=False)

    grounder = PaintPointGrounder(api_key="x")

    assert grounder.seed == 12


def test_hybrid_refinement_defaults_to_numbered_three_by_three_layout(monkeypatch):
    monkeypatch.delenv("PAINTPOINT_MONTAGE_CHUNK_SIZE", raising=False)
    monkeypatch.delenv(
        "PAINTPOINT_REFINEMENT_MONTAGE_CHUNK_SIZE",
        raising=False,
    )
    monkeypatch.delenv("PAINTPOINT_REFINEMENT_MONTAGE_COLS", raising=False)
    monkeypatch.delenv("PAINTPOINT_REFINEMENT_MONTAGE_TILE_SIZE", raising=False)

    grounder = PaintPointGrounder(api_key="x")

    assert grounder.montage_chunk_size == 16
    assert grounder.refinement_montage_chunk_size == 9
    assert grounder.refinement_montage_cols == 3
    assert grounder.refinement_montage_tile_size == 320

    monkeypatch.setenv("PAINTPOINT_REFINEMENT_MONTAGE_CHUNK_SIZE", "16")
    monkeypatch.setenv("PAINTPOINT_REFINEMENT_MONTAGE_COLS", "4")
    monkeypatch.setenv("PAINTPOINT_REFINEMENT_MONTAGE_TILE_SIZE", "180")
    overridden = PaintPointGrounder(api_key="x")
    assert overridden.refinement_montage_chunk_size == 16
    assert overridden.refinement_montage_cols == 4
    assert overridden.refinement_montage_tile_size == 180


def test_hybrid_refinement_montage_numbers_panels_outside_image_content():
    grounder = PaintPointGrounder(api_key="x")
    grounder.refinement_montage_cols = 3
    grounder.refinement_montage_tile_size = 100
    items = [
        {
            "image_bgr": np.full((40, 40, 3), 100 + idx, dtype=np.uint8),
            "source_origin_xy": [0.0, 0.0],
            "frame_index": idx,
        }
        for idx in range(9)
    ]

    montage, records = grounder._build_hybrid_refinement_montage(items)

    assert montage.size == (312, 384)
    assert [record["panel_label"] for record in records] == [f"P{idx:02d}" for idx in range(1, 10)]
    assert records[0]["tile_xywh"] == [0, 0, 104, 128]
    assert records[0]["image_placement_xywh"] == [2, 26, 100, 100]
    pixels = np.asarray(montage)
    assert np.max(pixels[2:26, 2:102]) > 200
    assert np.all(pixels[26:126, 2:102] == 100)

    prompt = grounder._build_hybrid_prompt(
        "mouse nose tip",
        9,
        refinement=True,
    )
    assert "exactly 9 visibly labeled panels" in prompt
    assert "P01 through P09" in prompt
    assert "navigation aids only" in prompt
    assert "Global relational words such as left, right" in prompt
    assert "Preserve the input aspect ratio, panel grid" in prompt
    assert "same canvas dimensions" not in prompt


def test_single_image_canvas_preserves_native_resolution_without_panel_furniture():
    grounder = PaintPointGrounder(api_key="x")
    image_bgr = np.zeros((488, 496, 3), dtype=np.uint8)
    image_bgr[:, :] = (5, 17, 231)

    canvas, records = grounder._build_single_image_canvas(
        {
            "image_bgr": image_bgr,
            "source_origin_xy": [0.0, 0.0],
            "frame_index": 0,
        }
    )

    assert canvas.size == (496, 488)
    assert records[0]["panel_label"] is None
    assert records[0]["tile_xywh"] == [0, 0, 496, 488]
    assert records[0]["image_placement_xywh"] == [0, 0, 496, 488]
    assert records[0]["scale_x"] == 1.0
    assert records[0]["scale_y"] == 1.0
    assert tuple(np.asarray(canvas)[0, 0]) == (231, 17, 5)


def test_single_image_full_target_prompt_uses_internal_association_marker():
    grounder = PaintPointGrounder(api_key="x")

    prompt = grounder._build_hybrid_prompt(
        "the center of the yellow object",
        1,
        refinement=False,
        region_mode="full_target",
        region_target="the complete yellow object",
        input_layout="single_image",
    )

    assert "one source image" in prompt
    assert "montage" not in prompt
    assert "P01" not in prompt
    assert "complete visible silhouette of the complete yellow object" in prompt
    assert "place one small solid red" in prompt
    assert "at the center of the yellow object" in prompt
    assert "internal association marker" in prompt
    assert "strictly inside the white mask" in prompt


def test_full_target_decoder_repairs_association_marker_hole():
    grounder = PaintPointGrounder(api_key="x")
    source, records = grounder._build_single_image_canvas(
        {
            "image_bgr": np.zeros((80, 100, 3), dtype=np.uint8),
            "source_origin_xy": [0.0, 0.0],
            "frame_index": 0,
        }
    )
    output = Image.new("RGB", source.size, (0, 0, 0))
    draw = ImageDraw.Draw(output)
    draw.rectangle([(5, 5), (45, 30)], fill=(255, 255, 255))
    draw.rectangle([(60, 35), (85, 60)], fill=(255, 255, 255))
    draw.ellipse([(69, 44), (75, 50)], fill=(255, 0, 0))

    annotation = grounder._extract_hybrid_annotations(
        output,
        source,
        records,
        require_linked_region=True,
        region_mode="full_target",
    )[0]

    assert annotation["valid"] is True
    assert annotation["point"] is not None
    assert annotation["red_marker_count"] == 1
    assert annotation["region"]["mask"].sum() > 0
    x, y = np.rint(annotation["point"]).astype(int)
    assert annotation["region"]["mask"][y, x] == 1
    assert annotation["region"]["mask"][10, 10] == 0


def test_hybrid_refinement_rejects_full_target_collapse_but_allows_landmark_tightening():
    coarse_mask = np.zeros((100, 100), dtype=np.uint8)
    coarse_mask[20:80, 20:80] = 1
    refined_mask = np.zeros((100, 100), dtype=np.uint8)
    refined_mask[45:55, 45:55] = 1
    coarse = {
        "point": [50, 50],
        "region": {
            "bbox": [20, 20, 80, 80],
            "centroid": [50, 50],
            "area": int(coarse_mask.sum()),
            "mask": coarse_mask,
        },
    }
    refined = {
        "point": [50, 50],
        "region": {
            "bbox": [45, 45, 55, 55],
            "centroid": [50, 50],
            "area": int(refined_mask.sum()),
            "mask": refined_mask,
        },
    }

    full_target = PaintPointGrounder._hybrid_refinement_validation(coarse, refined, region_mode="full_target")
    landmark = PaintPointGrounder._hybrid_refinement_validation(coarse, refined, region_mode="landmark")

    assert full_target["accepted"] is False
    assert full_target["reason"] == "full_target_refinement_collapsed_to_subpart"
    assert landmark["accepted"] is True


def test_hybrid_refinement_rejects_displaced_annotation_for_any_target_type():
    mask = np.ones((20, 20), dtype=np.uint8)
    coarse = {
        "point": [10, 10],
        "region": {"bbox": [0, 0, 20, 20], "centroid": [10, 10], "area": 400, "mask": mask},
    }
    refined = {
        "point": [90, 90],
        "region": {"bbox": [80, 80, 100, 100], "centroid": [90, 90], "area": 400, "mask": mask},
    }

    result = PaintPointGrounder._hybrid_refinement_validation(coarse, refined, region_mode="landmark")

    assert result["accepted"] is False
    assert result["reason"] == "refinement_displaced_from_coarse_target"


def test_detect_color_blobs_separates_hues():
    img = _green_canvas(200, 100)
    _draw_dot(img, 40, 50, (255, 0, 0), r=10)
    _draw_dot(img, 150, 50, (0, 0, 255), r=10)

    blobs = detect_color_blobs(img)

    assert len(blobs) == 2
    assert any(abs(b[3] - 0) < 20 or abs(b[3] - 360) < 20 for b in blobs)
    assert any(abs(b[3] - 240) < 20 for b in blobs)


def test_color_decoder_uses_brightness_when_rendered_hues_overlap():
    img = _green_canvas(200, 100)
    _draw_dot(img, 40, 50, (247, 15, 234), r=10)
    _draw_dot(img, 150, 50, (118, 10, 119), r=10)

    blobs = detect_color_blobs(img)
    matched = paintpoint_grounder._match_feature_colors_to_blobs(
        [(255, 0, 255), (128, 0, 128)],
        blobs,
    )

    assert len(blobs) == 2
    assert abs(blobs[0].hue - blobs[1].hue) < 10.0
    assert matched[0] is not None and matched[0].x == pytest.approx(40.0, abs=2.0)
    assert matched[1] is not None and matched[1].x == pytest.approx(150.0, abs=2.0)


def test_color_decoder_prefers_stronger_near_identical_duplicate():
    img = _green_canvas(200, 100)
    _draw_dot(img, 40, 50, (248, 147, 6), r=10)
    _draw_dot(img, 150, 50, (246, 143, 4), r=8)

    blobs = detect_color_blobs(img)
    matched = paintpoint_grounder._match_feature_colors_to_blobs(
        [(255, 128, 0)],
        blobs,
    )

    assert matched[0] is not None
    assert matched[0].x == pytest.approx(40.0, abs=2.0)


def test_color_decoder_rejects_spurious_color_for_missing_marker():
    img = _green_canvas(200, 100)
    _draw_dot(img, 40, 50, (250, 5, 2), r=10)

    matched = paintpoint_grounder._match_feature_colors_to_blobs(
        [(255, 0, 0), (0, 0, 255)],
        detect_color_blobs(img),
    )

    assert matched[0] is not None
    assert matched[1] is None


def test_ground_features_batch_uses_montage_and_zoom_refinement(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.refinement_montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    calls: list[dict] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append({"size": image.size, "prompt": prompt})
        out = _green_canvas(*image.size)
        if "visibly labeled panels" in prompt:
            return _draw_stage3_panel_dots(out, grounder, [(255, 0, 0)])
        if "zoomed refinement" in prompt:
            return _draw_panel_dots(
                out,
                tile_size=grounder.montage_tile_size,
                cols=grounder.montage_cols,
                colors=[(255, 0, 0)],
            )
        return _draw_panel_dots(
            out,
            tile_size=grounder.montage_tile_size,
            cols=grounder.montage_cols,
            colors=[(255, 0, 0), (0, 0, 255)],
        )

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(8)]

    result = grounder.ground_features_batch(frames, ["nose", "body center"])

    assert len(result) == 8
    assert all(len(row) == 2 for row in result)
    assert all(point is not None for row in result for point in row)
    assert len(calls) == 8  # One coarse and one refinement call per target/chunk.
    assert len(calls) <= len(frames)
    assert any("coarse grounding" in call["prompt"] for call in calls)
    assert any("final refinement" in call["prompt"] for call in calls)
    assert all("white target-region mask" in call["prompt"] for call in calls)
    assert all("solid black RGB(0,0,0)" in call["prompt"] for call in calls)


def test_hybrid_refinement_uses_dedicated_chunk_size(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.refinement_montage_chunk_size = 3
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls: list[str] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append(prompt)
        out = Image.new("RGB", image.size, (0, 0, 0))
        if "visibly labeled panels" in prompt:
            return _draw_stage3_panel_dots(out, grounder, [(255, 0, 0)])
        for y in range(32, image.size[1], 64):
            for x in range(32, image.size[0], 64):
                _draw_hybrid_mask_point(out, x, y)
        return out

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(8)]

    result = grounder.ground_hybrid_annotations_batch(
        frames,
        ["mouse nose tip"],
        target_names=["nose"],
    )

    coarse_calls = [prompt for prompt in calls if "coarse grounding" in prompt]
    refinement_calls = [prompt for prompt in calls if "final refinement" in prompt]
    assert len(coarse_calls) == 2
    assert len(refinement_calls) == 3
    assert all(row[0] is not None for row in result)


def test_hybrid_annotations_return_full_frame_mask_for_static_regions(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = 96
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    prompts: list[str] = []

    def fake_edit(image: Image.Image, prompt: str):
        prompts.append(prompt)
        out = Image.new("RGB", image.size, (0, 0, 0))
        draw = ImageDraw.Draw(out)
        if "visibly labeled panels" in prompt:
            for x0, y0 in _stage3_panel_origins(out, grounder):
                draw.rectangle(
                    [(x0 + 80, y0 + 80), (x0 + 240, y0 + 240)],
                    fill=(255, 255, 255),
                )
                draw.ellipse(
                    [(x0 + 155, y0 + 155), (x0 + 165, y0 + 165)],
                    fill=(255, 0, 0),
                )
        else:
            cx, cy = image.size[0] / 2, image.size[1] / 2
            draw.rectangle(
                [(cx - 24, cy - 24), (cx + 24, cy + 24)],
                fill=(255, 255, 255),
            )
            draw.ellipse(
                [(cx - 5, cy - 5), (cx + 5, cy + 5)],
                fill=(255, 0, 0),
            )
        return out

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frame = np.zeros((100, 140, 3), dtype=np.uint8)

    result = grounder.ground_hybrid_annotations_batch(
        [frame],
        ["left white object"],
        target_names=["left_object"],
        region_modes=["full_target"],
    )

    annotation = result[0][0]
    assert annotation is not None
    assert annotation["region_mode"] == "full_target"
    assert annotation["region"]["mask"].shape == frame.shape[:2]
    assert annotation["region"]["mask"].sum() > 0
    assert len(prompts) == 2
    assert all("complete visible silhouette" in prompt for prompt in prompts)


def test_single_image_full_target_pipeline_keeps_native_source_and_paired_point(
    monkeypatch,
):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls: list[dict] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append({"size": image.size, "prompt": prompt})
        output = Image.new("RGB", image.size, (0, 0, 0))
        draw = ImageDraw.Draw(output)
        if len(calls) == 1:
            draw.rectangle([(45, 30), (95, 70)], fill=(255, 255, 255))
            draw.ellipse([(67, 47), (73, 53)], fill=(255, 0, 0))
        else:
            draw.rectangle([(50, 70), (270, 250)], fill=(255, 255, 255))
            draw.ellipse([(157, 157), (163, 163)], fill=(255, 0, 0))
        return output

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frame = np.zeros((100, 140, 3), dtype=np.uint8)

    result = grounder.ground_hybrid_annotations_batch(
        [frame],
        ["the complete yellow object"],
        target_names=["yellow_object"],
        region_modes=["full_target"],
        input_layout="single_image",
    )

    assert [call["size"] for call in calls] == [(140, 100), (320, 320)]
    assert all("one source image" in call["prompt"] for call in calls)
    assert all("place one small solid red" in call["prompt"] for call in calls)
    assert "Global relational words such as left, right" in calls[1]["prompt"]
    annotation = result[0][0]
    assert annotation is not None
    assert annotation["point"] is not None
    assert annotation["grounding_stage"] == "refined_hybrid"
    assert annotation["refinement_status"] == "accepted"
    assert annotation["region"]["mask"].shape == (100, 140)
    assert annotation["region"]["mask"].sum() > 0


@pytest.mark.parametrize("failure", ["empty", "provider_error"])
def test_hybrid_pipeline_keeps_valid_coarse_annotation_when_refinement_fails(monkeypatch, failure):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    call_count = 0

    def fake_edit(image: Image.Image, _prompt: str):
        nonlocal call_count
        call_count += 1
        output = Image.new("RGB", image.size, (0, 0, 0))
        if call_count == 1:
            draw = ImageDraw.Draw(output)
            draw.rectangle([(35, 25), (90, 75)], fill=(255, 255, 255))
            draw.ellipse([(59, 47), (65, 53)], fill=(255, 0, 0))
        elif failure == "provider_error":
            raise RuntimeError("unavailable")
        return output

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    result = grounder.ground_hybrid_annotations_batch(
        [np.zeros((100, 140, 3), dtype=np.uint8)],
        ["a representative interior point of the yellow object"],
        target_names=["yellow_object"],
        region_modes=["full_target"],
        region_targets=["the complete yellow object"],
        input_layout="single_image",
    )

    annotation = result[0][0]
    assert annotation is not None
    assert annotation["grounding_stage"] == "coarse_hybrid"
    assert annotation["refinement_status"] == "unavailable_or_rejected_kept_coarse"
    assert annotation["point"] is not None
    assert annotation["region"]["mask"].sum() > 0


def test_missing_coarse_chunk_keeps_the_other_frames_in_order(monkeypatch):
    grounder = PaintPointGrounder(api_key="unused")
    grounder.montage_chunk_size = 1
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def runs(jobs, worker):
        completed = []
        for job in jobs:
            frame = job["records"][0]["frame_index"]
            if frame == 1 or "visibly labeled panels" in job["prompt"]:
                completed.append((None, RuntimeError("chunk failed")))
            else:
                output = Image.new("RGB", job["montage"].size)
                _draw_hybrid_mask_point(output, 18 + frame * 10, 32)
                completed.append((output, None))
        return completed

    monkeypatch.setattr(grounder, "_run_api_jobs", runs)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
    result = grounder.ground_features_batch(frames, ["nose"])
    assert result[1] == [None]
    np.testing.assert_allclose(result[0][0], [18, 32], atol=1)
    np.testing.assert_allclose(result[2][0], [38, 32], atol=1)


def test_total_failure_of_coarse_grounding_identifies_the_target(monkeypatch):
    grounder = PaintPointGrounder(api_key="unused")
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def unavailable(montage, prompt):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(grounder, "_edit_with_fallback", unavailable)
    with pytest.raises(RuntimeError, match="coarse API calls all failed for 'nose'"):
        grounder.ground_features_batch([np.zeros((64, 64, 3), dtype=np.uint8)], ["nose"])


def test_ground_features_batch_jointly_grounds_explicit_unordered_group(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    calls: list[str] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append(prompt)
        out = Image.new("RGB", image.size, (0, 0, 0))
        if "visibly labeled panels" in prompt:
            for x0, y0 in _stage3_panel_origins(out, grounder):
                if "unordered landmark group" in prompt:
                    _draw_hybrid_mask_point(out, x0 + 67, y0 + 160)
                    _draw_hybrid_mask_point(out, x0 + 240, y0 + 160)
                else:
                    _draw_hybrid_mask_point(out, x0 + 160, y0 + 160)
            return out
        if "unordered landmark group" in prompt:
            for panel_idx in range(4):
                col = panel_idx % grounder.montage_cols
                row = panel_idx // grounder.montage_cols
                x0 = col * grounder.montage_tile_size
                y0 = row * grounder.montage_tile_size
                _draw_dot(out, x0 + 18, y0 + 32, (255, 0, 0), r=3)
                _draw_dot(out, x0 + 44, y0 + 32, (255, 0, 0), r=3)
            return out
        return _draw_panel_dots(
            out,
            tile_size=grounder.montage_tile_size,
            cols=grounder.montage_cols,
            colors=[(255, 0, 0)],
        )

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(4)]

    result = grounder.ground_features_batch(
        frames,
        ["mouse nose tip", "center of one visible mouse ear", "center of another visible mouse ear"],
        target_names=["nose", "ear_a", "ear_b"],
        unordered_groups=[
            {
                "name": "ears",
                "indices": [1, 2],
                "labels": ["ear_a", "ear_b"],
            }
        ],
    )

    assert len(result) == 4
    assert all(len(row) == 3 for row in result)
    assert all(point is not None for row in result for point in row)
    assert len(calls) == 4  # One single + one grouped unit, each coarse and refined.
    group_prompts = [prompt for prompt in calls if "unordered landmark group" in prompt]
    assert len(group_prompts) == 2
    assert all("SET of 2 distinct interchangeable" in prompt for prompt in group_prompts)
    assert all("Never place two dots" in prompt for prompt in group_prompts)
    for row in result:
        assert not np.allclose(row[1], row[2])


def test_unordered_decoder_does_not_duplicate_one_region_across_slots():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    source, records = grounder._build_montage(
        [
            {
                "image_bgr": np.zeros((96, 96, 3), dtype=np.uint8),
                "source_origin_xy": [0.0, 0.0],
                "frame_index": 0,
            }
        ]
    )
    output = Image.new("RGB", source.size, (0, 0, 0))
    draw = ImageDraw.Draw(output)
    draw.ellipse([(18, 28), (76, 68)], fill=(255, 255, 255))
    draw.ellipse([(28, 43), (34, 49)], fill=(255, 0, 0))
    draw.ellipse([(60, 43), (66, 49)], fill=(255, 0, 0))

    annotations = grounder._extract_hybrid_unordered_annotations(
        output,
        source,
        records,
        expected_count=2,
    )[0]

    assert sum(bool(item["valid"]) for item in annotations) == 1


def test_hybrid_decoder_keeps_red_linked_white_regions_in_every_image_corner():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    source, records = grounder._build_montage(
        [
            {
                "image_bgr": np.zeros((96, 96, 3), dtype=np.uint8),
                "source_origin_xy": [0.0, 0.0],
                "frame_index": 0,
            }
        ]
    )

    for x, y in ((12, 12), (84, 12), (84, 84), (12, 84)):
        output = Image.new("RGB", source.size, (0, 0, 0))
        _draw_hybrid_mask_point(output, x, y)

        annotation = grounder._extract_hybrid_annotations(
            output,
            source,
            records,
            require_linked_region=True,
        )[0]

        assert annotation["valid"] is True
        assert annotation["point"] is not None
        assert annotation["region"] is not None


def test_hybrid_decoder_ignores_sparse_panel_furniture_component():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    source, records = grounder._build_montage(
        [
            {
                "image_bgr": np.zeros((96, 96, 3), dtype=np.uint8),
                "source_origin_xy": [0.0, 0.0],
                "frame_index": 0,
            }
        ]
    )
    output = Image.new("RGB", source.size, (0, 0, 0))
    draw = ImageDraw.Draw(output)
    draw.rectangle([(0, 0), (95, 95)], outline=(255, 255, 255), width=2)
    _draw_hybrid_mask_point(output, 48, 48)

    annotation = grounder._extract_hybrid_annotations(
        output,
        source,
        records,
        require_linked_region=True,
    )[0]

    assert annotation["valid"] is True
    assert annotation["white_region_count"] == 2
    assert annotation["linked_region_count"] == 1
    x1, y1, x2, y2 = annotation["region"]["bbox"]
    assert x2 - x1 < 30 and y2 - y1 < 30


def test_hybrid_decoder_links_marker_that_erased_small_mask_center():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    source, records = grounder._build_montage(
        [
            {
                "image_bgr": np.zeros((96, 96, 3), dtype=np.uint8),
                "source_origin_xy": [0.0, 0.0],
                "frame_index": 0,
            }
        ]
    )
    output = Image.new("RGB", source.size, (0, 0, 0))
    draw = ImageDraw.Draw(output)
    draw.rectangle([(42, 42), (54, 54)], fill=(255, 255, 255))
    draw.ellipse([(44, 44), (52, 52)], fill=(255, 0, 0))

    annotation = grounder._extract_hybrid_annotations(
        output,
        source,
        records,
        require_linked_region=True,
    )[0]

    assert annotation["valid"] is True
    assert annotation["linked_region_count"] == 1


@pytest.mark.parametrize("source_shape", [(96, 96), (480, 960), (960, 480)])
@pytest.mark.parametrize("output_size", [(96, 96), (192, 144)])
@pytest.mark.parametrize("boundary", [False, True])
def test_hybrid_marker_link_is_independent_of_source_scale(source_shape, output_size, boundary):
    grounder = PaintPointGrounder(api_key="x")
    source = Image.new("RGB", (96, 96))
    height, width = source_shape
    record = {
        "tile_xywh": [0, 0, 96, 96],
        "image_placement_xywh": [8, 8, 80, 80],
        "source_shape_hw": [height, width],
        "source_frame_shape_hw": None,  # coarse stage-summary round trip
        "source_origin_xy": [0, 0],
        "scale_x": 80 / width,
        "scale_y": 80 / height,
    }
    output = Image.new("RGB", source.size)
    draw = ImageDraw.Draw(output)
    draw.rectangle([(48 if boundary else 30, 30), (66, 66)], fill="white")
    # A large, elongated marker must be linked by its footprint, not radius
    # inferred from area or a tolerance in source pixels.
    draw.ellipse([(36, 44), (60, 52)], fill="red")
    output = output.resize(output_size, Image.Resampling.NEAREST)
    annotation = grounder._extract_hybrid_annotations(
        output,
        source,
        [record],
        require_linked_region=True,
    )[0]
    assert annotation["valid"]
    np.testing.assert_allclose(annotation["point"], [width / 2, height / 2], atol=max(source_shape) / 80)


@pytest.mark.parametrize("unordered", [False, True])
@pytest.mark.parametrize("gap, expected", [(0, True), (1, True), (8, False)])
def test_hybrid_marker_footprint_link_gap(unordered, gap, expected):
    grounder = PaintPointGrounder(api_key="x")
    source = Image.new("RGB", (128, 128))
    record = {
        "tile_xywh": [0, 0, 128, 128],
        "image_placement_xywh": [0, 0, 128, 128],
        "source_shape_hw": [1024, 1024],
        "scale_x": 0.125,
        "scale_y": 0.125,
    }
    output = Image.new("RGB", source.size)
    draw = ImageDraw.Draw(output)
    for y in [32, 96] if unordered else [32]:
        draw.rectangle([(48 + gap, y - 10), (65 + gap, y + 10)], fill="white")
        draw.rectangle([(32, y - 3), (47, y + 3)], fill="red")
    if unordered:
        annotations = grounder._extract_hybrid_unordered_annotations(
            output,
            source,
            [record],
            expected_count=2,
        )[0]
    else:
        annotations = grounder._extract_hybrid_annotations(
            output,
            source,
            [record],
            require_linked_region=True,
        )
    assert all(item["valid"] == expected for item in annotations)


def test_unordered_decoder_does_not_pair_dot_with_panel_furniture():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    source, records = grounder._build_montage(
        [
            {
                "image_bgr": np.zeros((96, 96, 3), dtype=np.uint8),
                "source_origin_xy": [0.0, 0.0],
                "frame_index": 0,
            }
        ]
    )
    output = Image.new("RGB", source.size, (0, 0, 0))
    draw = ImageDraw.Draw(output)
    draw.rectangle([(0, 0), (95, 95)], outline=(255, 255, 255), width=2)
    _draw_hybrid_mask_point(output, 30, 45)
    draw.ellipse([(63, 43), (67, 47)], fill=(255, 0, 0))

    annotations = grounder._extract_hybrid_unordered_annotations(
        output,
        source,
        records,
        expected_count=2,
    )[0]

    valid = [item for item in annotations if item["valid"]]
    assert len(valid) == 1
    x1, y1, x2, y2 = valid[0]["region"]["bbox"]
    assert x2 - x1 < 30 and y2 - y1 < 30


def test_top_left_hybrid_annotation_is_passed_to_refinement(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_cols = 1
    grounder.montage_chunk_size = 1
    grounder.montage_tile_size = 96
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    prompts: list[str] = []

    def fake_edit(image: Image.Image, prompt: str):
        prompts.append(prompt)
        output = Image.new("RGB", image.size, (0, 0, 0))
        if "visibly labeled panels" in prompt:
            x0, y0 = _stage3_panel_origins(output, grounder)[0]
            center = grounder.refinement_montage_tile_size / 2.0
            _draw_hybrid_mask_point(output, x0 + center, y0 + center)
            return output
        _draw_hybrid_mask_point(output, 12, 12)
        return output

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)

    result = grounder.ground_features_batch(
        [np.zeros((96, 96, 3), dtype=np.uint8)],
        ["upper-left corner of the arena floor"],
        target_names=["upper_left_corner"],
    )

    assert len(prompts) == 2
    assert "coarse grounding" in prompts[0]
    assert "final refinement" in prompts[1]
    assert result[0][0] is not None


def test_segmentation_only_decoder_retains_panel_label_suppression():
    grounder = PaintPointGrounder(api_key="x")
    output = Image.new("RGB", (96, 96), (0, 0, 0))
    _draw_hybrid_mask_point(output, 12, 12)

    assert grounder._white_mask_candidates(output) == []
    assert len(grounder._white_mask_candidates(output, suppress_panel_labels=False)) == 1


def test_hybrid_stage_overlay_does_not_render_rejected_point_as_accepted(tmp_path):
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    grounder.set_stage_output_dir(tmp_path)
    montage, records = grounder._build_montage(
        [
            {
                "image_bgr": np.zeros((96, 96, 3), dtype=np.uint8),
                "source_origin_xy": [0.0, 0.0],
                "frame_index": 0,
            }
        ]
    )

    grounder._save_hybrid_stage_artifacts(
        ["invalid"],
        "invalid",
        montage=montage,
        prompt="test",
        gemini_output=Image.new("RGB", montage.size, (0, 0, 0)),
        records=records,
        annotations=[
            {
                "valid": False,
                "point": np.array([12.0, 12.0], dtype=np.float32),
                "region": None,
                "red_marker_count": 1,
                "white_region_count": 0,
                "linked_region_count": 0,
            }
        ],
        target="corner",
        target_label="corner",
        stage="coarse_hybrid",
    )

    overlay = cv2.imread(str(tmp_path / "invalid/invalid_overlay.png"))
    assert overlay is not None
    assert tuple(overlay[12, 12]) == (0, 150, 255)  # rejected, not accepted green
    summary = json.loads((tmp_path / "invalid/summary.json").read_text())
    assert summary["panels"][0]["selection_status"] == "rejected"
    assert summary["panels"][0]["selected_point"] is None
    summary = json.loads((tmp_path / "invalid/summary.json").read_text())
    assert summary["panels"][0]["valid"] is False
    assert summary["panels"][0]["point"] == [12.0, 12.0]


def test_keypoint_prompts_allow_abstention_for_invisible_targets():
    grounder = PaintPointGrounder(api_key="x")
    prompts = [
        grounder._build_coarse_prompt([("nose", ("red", (255, 0, 0), 0.0))], 1),
        grounder._build_hybrid_prompt("visual center of the subject", 1, refinement=False),
        grounder._build_hybrid_unordered_prompt(
            ["one matching marker", "another matching marker"],
            1,
            refinement=False,
            group_name="markers",
        ),
    ]

    for prompt in prompts:
        lower = prompt.lower()
        assert "clearly visible" in lower
        assert "draw no" in lower or "leave that panel black" in lower
        assert "not visible" in lower or "outside" in lower or "cannot be identified" in lower


def _hybrid_target_batch(monkeypatch, tile_size):
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = tile_size
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls = []

    def fake_edit(image, prompt):
        calls.append(prompt)
        out = _green_canvas(*image.size)
        if "visibly labeled panels" in prompt:
            return _draw_stage3_panel_dots(out, grounder, [(255, 0, 0)])
        return _draw_panel_dots(out, tile_size=tile_size, cols=2, colors=[(255, 0, 0)])

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    return grounder, calls


def test_ground_features_batch_treats_tail_base_as_a_hybrid_target(monkeypatch):
    grounder, calls = _hybrid_target_batch(monkeypatch, 96)
    frames = [np.full((96, 96, 3), i, dtype=np.uint8) for i in range(4)]

    result = grounder.ground_features_batch(
        frames,
        [
            "mouse nose tip",
            "mouse left ear",
            "mouse right ear",
            "center of the mouse body",
            "where the tail meets the body",
        ],
        target_names=["nose", "left_ear", "right_ear", "body_center", "tail_base"],
    )

    assert all(row[4] is not None for row in result)
    assert len(calls) == 10
    assert all("Advanced PaintPoint hybrid" in prompt for prompt in calls)
    assert any("where the tail meets the body" in prompt for prompt in calls)


def test_ground_features_batch_does_not_infer_unordered_identity_from_numbered_names(monkeypatch):
    grounder, calls = _hybrid_target_batch(monkeypatch, 64)
    frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(4)]

    result = grounder.ground_features_batch(
        frames,
        ["first semantic marker", "second semantic marker", "object body center"],
        target_names=["marker1", "marker2", "body_center"],
    )

    assert len(result) == 4
    assert all(len(row) == 3 for row in result)
    assert all(point is not None for row in result for point in row)
    assert len(calls) == 6
    assert all("Advanced PaintPoint hybrid" in prompt for prompt in calls)


def test_ground_features_batch_handles_ordered_chain_landmarks(monkeypatch):
    grounder, calls = _hybrid_target_batch(monkeypatch, 160)
    frames = [np.full((160, 160, 3), i, dtype=np.uint8) for i in range(4)]
    targets = [
        f"point {idx} of 10 equally distributed along the visible long axis of the car from one end to the other"
        for idx in range(1, 11)
    ]
    target_names = [f"car_axis_{idx}" for idx in range(1, 11)]

    result = grounder.ground_features_batch(frames, targets, target_names=target_names)

    assert len(result) == 4
    assert all(len(row) == 10 for row in result)
    assert len(calls) == 20
    assert all("Advanced PaintPoint hybrid" in prompt for prompt in calls)
    assert all(point is not None for row in result for point in row)


def test_ground_features_batch_handles_explicit_chain_endpoints(monkeypatch):
    grounder, calls = _hybrid_target_batch(monkeypatch, 160)
    frames = [np.full((160, 160, 3), i, dtype=np.uint8) for i in range(4)]
    targets = [
        "base of the tail where it meets the body",
        *[
            f"tail about {idx}-ninths of the way from tail base to tail tip along the tail curve"
            for idx in range(1, 9)
        ],
        "tip of the tail",
    ]
    target_names = ["tail_base", *[f"tail_p{idx}" for idx in range(1, 9)], "tail_tip"]

    result = grounder.ground_features_batch(frames, targets, target_names=target_names)

    assert len(result) == 4
    assert all(len(row) == 10 for row in result)
    assert len(calls) == 20
    assert all("Advanced PaintPoint hybrid" in prompt for prompt in calls)
    assert all(point is not None for row in result for point in row)


def test_ordered_chain_stage_artifacts_record_rejection_and_keep_coarse(tmp_path, monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 1
    grounder.montage_cols = 1
    grounder.montage_tile_size = 96
    grounder.set_stage_output_dir(tmp_path)
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def fake_edit(image: Image.Image, prompt: str):
        out = _green_canvas(*image.size)
        _draw_dot(out, 20, 30, (255, 0, 0), r=4)
        return out

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.full((96, 96, 3), 80, dtype=np.uint8)]
    targets = [
        "point 1 of 3 equally distributed along the tail from base to tip",
        "point 2 of 3 equally distributed along the tail from base to tip",
        "point 3 of 3 equally distributed along the tail from base to tip",
    ]
    target_names = ["tail_p1", "tail_p2", "tail_p3"]

    result = grounder.ground_features_batch(frames, targets, target_names=target_names)

    summary = json.loads(
        (tmp_path / "stage3_refined_hybrid/tail_p1/chunk_01/summary.json").read_text(encoding="utf-8")
    )
    assert summary["representation"] == "paired_white_target_region_mask_and_red_landmark_point"
    assert summary["valid_panels"] == 0
    assert summary["panels"][0]["selection_status"] == "coarse_kept"
    assert summary["panels"][0]["refinement_validation"]["accepted"] is False
    assert all(point is not None for point in result[0])


def test_target_local_crop_uses_7_5_percent_input_crop_context_per_side_for_single_seed():
    grounder = PaintPointGrounder(api_key="x")
    bounds = grounder._target_local_crop_bounds(
        (1000, 800, 3),
        [np.array([410.0, 520.0], dtype=np.float32)],
    )

    x1, y1, x2, y2 = bounds
    side = max(x2 - x1, y2 - y1)
    crop_center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
    assert not hasattr(grounder, "refinement_point_pad")
    assert not hasattr(grounder, "refinement_group_pad")
    assert side == 150
    assert np.linalg.norm(crop_center - np.array([410.0, 520.0], dtype=np.float32)) <= 1.0


def test_wide_crops_use_aspect_aware_montage_cells_without_empty_slots():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 4
    grounder.montage_tile_size = 100
    frames = [np.full((120, 360, 3), 100 + idx, dtype=np.uint8) for idx in range(6)]

    montage, records = grounder._build_montage(
        [
            {"image_bgr": frame, "source_origin_xy": [0.0, 0.0], "frame_index": idx}
            for idx, frame in enumerate(frames)
        ]
    )

    assert montage.size == (600, 300)
    assert [record["tile_xywh"] for record in records] == [
        [0, 0, 300, 100],
        [300, 0, 300, 100],
        [0, 100, 300, 100],
        [300, 100, 300, 100],
        [0, 200, 300, 100],
        [300, 200, 300, 100],
    ]
    assert all(record["image_placement_xywh"][2:] == [300, 100] for record in records)
    assert not np.any(np.all(np.asarray(montage) == 242, axis=2))


def test_square_crops_use_compact_montage_grid_without_empty_slots():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 4
    grounder.montage_tile_size = 100
    frames = [np.full((120, 120, 3), 100 + idx, dtype=np.uint8) for idx in range(6)]

    montage, records = grounder._build_montage(
        [
            {"image_bgr": frame, "source_origin_xy": [0.0, 0.0], "frame_index": idx}
            for idx, frame in enumerate(frames)
        ]
    )

    assert montage.size == (300, 200)
    assert [record["tile_xywh"] for record in records] == [
        [0, 0, 100, 100],
        [100, 0, 100, 100],
        [200, 0, 100, 100],
        [0, 100, 100, 100],
        [100, 100, 100, 100],
        [200, 100, 100, 100],
    ]
    assert not np.any(np.all(np.asarray(montage) == 242, axis=2))


def test_wide_montage_point_round_trip_uses_rectangular_tile_geometry():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 4
    grounder.montage_tile_size = 100
    source_point = np.array([288.0, 84.0], dtype=np.float32)
    frames = [np.full((120, 360, 3), 128, dtype=np.uint8) for _ in range(6)]
    montage, records = grounder._build_montage(
        [
            {"image_bgr": frame, "source_origin_xy": [0.0, 0.0], "frame_index": idx}
            for idx, frame in enumerate(frames)
        ]
    )
    out = _green_canvas(*montage.size)
    montage_xy = grounder._point_to_montage_xy(source_point, records[4])
    assert montage_xy is not None
    _draw_dot(out, int(round(montage_xy[0])), int(round(montage_xy[1])), (255, 0, 0), r=5)

    points = grounder._extract_montage_points(out, montage, records, [(255, 0, 0)])

    assert all(panel[0] is None for panel in points[:4])
    np.testing.assert_allclose(points[4][0], source_point, atol=3.0)
    assert points[5][0] is None


def test_head_extraction_preserves_distinct_ear_identities():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 64
    frame = np.full((40, 40, 3), 128, dtype=np.uint8)
    montage, records = grounder._build_montage(
        [{"image_bgr": frame, "source_origin_xy": [0.0, 0.0], "frame_index": 0}]
    )
    out = _green_canvas(*montage.size)

    # Make the yellow blob larger than the ears. The extractor must classify by
    # nearest intended head-landmark color, not by broad overlapping hue bands.
    _draw_dot(out, 32, 24, (255, 255, 0), r=8)
    _draw_dot(out, 20, 42, (255, 0, 0), r=5)
    _draw_dot(out, 44, 42, (0, 0, 255), r=5)

    result = grounder._extract_montage_points(
        out,
        montage,
        records,
        [(255, 255, 0), (255, 0, 0), (0, 0, 255)],
    )[0]

    nose = np.asarray(result[0], dtype=np.float32)
    ears = [np.asarray(point, dtype=np.float32) for point in result[1:]]
    assert len(ears) == 2
    assert all(np.linalg.norm(ear - nose) > 4.0 for ear in ears)


def test_padded_crop_extraction_rejects_points_outside_original_frame():
    grounder = PaintPointGrounder(api_key="x")
    grounder.montage_cols = 1
    grounder.montage_tile_size = 48
    crop = np.full((48, 48, 3), 128, dtype=np.uint8)
    montage, records = grounder._build_montage(
        [
            {
                "image_bgr": crop,
                "source_origin_xy": [-24.0, -24.0],
                "source_frame_shape_hw": [125, 94],
                "frame_index": 0,
            }
        ]
    )
    out = _green_canvas(*montage.size)
    _draw_dot(out, 5, 5, (255, 0, 0), r=4)

    points = grounder._extract_montage_points(out, montage, records, [(255, 0, 0)])

    assert points[0][0] is None


def test_ground_features_batch_writes_stage_artifacts(tmp_path, monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    grounder.set_stage_output_dir(tmp_path)
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def fake_edit(image: Image.Image, prompt: str):
        out = _green_canvas(*image.size)
        if "zoomed refinement" in prompt:
            return _draw_panel_dots(
                out,
                tile_size=grounder.montage_tile_size,
                cols=grounder.montage_cols,
                colors=[(255, 0, 0)],
            )
        return _draw_panel_dots(
            out,
            tile_size=grounder.montage_tile_size,
            cols=grounder.montage_cols,
            colors=[(255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)],
        )

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(4)]

    grounder.ground_features_batch(
        frames,
        ["mouse nose tip", "mouse left ear", "mouse right ear", "center of the mouse body"],
    )

    expected_files = [
        "stage2_coarse_hybrid/nose/chunk_01/coarse_nose_source.png",
        "stage2_coarse_hybrid/nose/chunk_01/coarse_nose_gemini_output.png",
        "stage2_coarse_hybrid/nose/chunk_01/coarse_nose_overlay.png",
        "stage2_coarse_hybrid/nose/chunk_01/summary.json",
        "stage3_refined_hybrid/nose/chunk_01/refined_nose_source.png",
        "stage3_refined_hybrid/nose/chunk_01/refined_nose_gemini_output.png",
        "stage3_refined_hybrid/nose/chunk_01/refined_nose_overlay.png",
        "stage3_refined_hybrid/nose/chunk_01/summary.json",
        "stage3_refined_hybrid/body_center/chunk_01/refined_body_center_source.png",
        "stage3_refined_hybrid/body_center/chunk_01/refined_body_center_gemini_output.png",
        "stage3_refined_hybrid/body_center/chunk_01/refined_body_center_overlay.png",
        "stage3_refined_hybrid/body_center/chunk_01/summary.json",
    ]
    for relative_path in expected_files:
        assert (tmp_path / relative_path).exists()

    summary = json.loads(
        (tmp_path / "stage3_refined_hybrid/nose/chunk_01/summary.json").read_text(encoding="utf-8")
    )
    assert summary["target"] == "mouse nose tip"
    assert summary["representation"] == "paired_white_target_region_mask_and_red_landmark_point"
    assert len(summary["panels"]) == 4


def test_point_only_legacy_api_is_removed_and_full_target_hybrid_is_available():
    grounder = PaintPointGrounder(api_key="x")

    assert not hasattr(grounder, "ground_points_batch")
    assert not hasattr(grounder, "ground_points")
    assert not hasattr(grounder, "ground_frame")

    prompt = grounder._build_hybrid_prompt(
        "left white object",
        1,
        refinement=False,
        region_mode="full_target",
    )
    assert "complete visible silhouette" in prompt
    assert "solid white" in prompt
    assert "solid red" in prompt


def test_ground_features_batch_does_not_reactivate_point_only_manual_panels(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 2
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls: list[dict] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append({"size": image.size, "prompt": prompt})
        out = _green_canvas(*image.size)
        if "visibly labeled panels" in prompt:
            return _draw_stage3_panel_dots(out, grounder, [(255, 0, 0)])
        return _draw_panel_dots(
            out,
            tile_size=grounder.montage_tile_size,
            cols=grounder.montage_cols,
            colors=[(255, 0, 0)],
        )

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(2)]
    examples = [
        {
            "image_bgr": np.zeros((64, 64, 3), dtype=np.uint8),
            "points": {"nose": [16.0, 22.0]},
        }
    ]

    points_by_frame = grounder.ground_features_batch(
        frames,
        ["nose"],
        target_names=["nose"],
        examples=examples,
    )

    assert len(points_by_frame) == 2
    assert all(point is not None and np.isfinite(point).all() for row in points_by_frame for point in row)
    assert len(calls) == 2
    assert calls[0]["size"] == (128, 64)
    assert all("Advanced PaintPoint hybrid" in call["prompt"] for call in calls)
    assert all("manual example" not in call["prompt"].lower() for call in calls)


def test_raw_frame_refinement_keeps_real_context_outside_roi():
    grounder = PaintPointGrounder(api_key="x")
    grounder.refinement_pad_fraction = 0.15
    roi = np.full((100, 100, 3), 80, dtype=np.uint8)
    raw = np.full((1000, 800, 3), 25, dtype=np.uint8)
    raw[400:500, 300:400] = 80

    item = grounder._hybrid_group_refinement_crop_item(
        [roi],
        0,
        [{"point": [5, 5], "region": {"bbox": [0, 0, 10, 10]}}],
        refinement_frames_bgr=[raw],
        refinement_origins_xy=[[300.0, 400.0]],
    )

    image = item["image_bgr"]
    assert image.shape == (64, 64, 3)
    np.testing.assert_allclose(item["source_origin_xy"], [-27, -27], atol=1)
    assert np.all(image[0, 0] == 25)
    assert np.all(image[32, 32] == 80)
    np.testing.assert_array_equal(image, raw[373:437, 273:337])


@pytest.mark.parametrize(
    "frames, origins, message",
    [
        ([None], [[300, 400]], "context is invalid"),
        ([], [[300, 400]], "context is incomplete"),
        ([np.zeros((120, 120, 3))], None, "origin is required"),
        ([np.zeros((120, 120, 3))], [], "origins are incomplete"),
        ([np.zeros((120, 120, 3))], [[float("nan"), 400]], "origin is invalid"),
    ],
)
def test_raw_frame_refinement_rejects_missing_context(frames, origins, message):
    grounder = PaintPointGrounder(api_key="x")
    roi = np.full((100, 100, 3), 80, dtype=np.uint8)

    with pytest.raises(RuntimeError, match=message):
        grounder._hybrid_group_refinement_crop_item(
            [roi],
            0,
            [{"point": [50, 50], "region": {"bbox": [32, 32, 54, 54]}}],
            refinement_frames_bgr=frames,
            refinement_origins_xy=origins,
        )


def test_raw_frame_refinement_crop_is_consistent_across_roi_sizes():
    grounder = PaintPointGrounder(api_key="x")
    rois = [
        np.full((85, 171, 3), 80, dtype=np.uint8),
        np.full((150, 103, 3), 80, dtype=np.uint8),
        np.full((104, 84, 3), 80, dtype=np.uint8),
    ]
    raw_frames = [np.full((488, 496, 3), 25, dtype=np.uint8) for _ in rois]
    origins = [[100.0, 100.0] for _ in rois]

    crops = [
        grounder._hybrid_group_refinement_crop_item(
            rois,
            frame_idx,
            [{"point": [40, 40], "region": {"bbox": [32, 32, 54, 54]}}],
            refinement_frames_bgr=raw_frames,
            refinement_origins_xy=origins,
        )["image_bgr"]
        for frame_idx in range(len(rois))
    ]

    assert {crop.shape for crop in crops} == {(64, 64, 3)}


def test_padded_refinement_crop_uses_neutral_border_not_replicated_pixels():
    frame = np.full((10, 10, 3), 25, dtype=np.uint8)
    crop, _origin, _shape = PaintPointGrounder._crop_bgr_with_padding(frame, (-5, -5, 5, 5))

    assert crop.shape == (10, 10, 3)
    assert np.all(crop[0, 0] == 242)
    assert np.all(crop[-1, -1] == 25)


def test_paintpoint_manual_examples_for_object_crops_converts_points():
    from interactive_tools import _paintpoint_manual_examples_for_object_crops

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    examples = [
        {
            "image_bgr": frame,
            "frame_index": 5,
            "points": {
                "nose": [50.0, 55.0],
                "left_ear": [45.0, 50.0],
                "outside": [100.0, 100.0],
            },
        }
    ]
    entries = [
        {
            "raw_frame_idx": 4,
            "transform": {
                "crop_x1": 37,
                "crop_y1": 37,
                "crop_x2": 63,
                "crop_y2": 73,
            },
        }
    ]

    cropped = _paintpoint_manual_examples_for_object_crops(
        examples,
        entries,
        point_labels=["nose", "left_ear"],
        object_name="mouse",
    )

    assert len(cropped) == 1
    assert cropped[0]["image_bgr"].shape[:2] == (36, 26)
    assert cropped[0]["points"]["nose"] == [13.0, 18.0]
    assert cropped[0]["points"]["left_ear"] == [8.0, 13.0]
    assert "outside" not in cropped[0]["points"]
    assert cropped[0]["source_crop_frame_index"] == 4


def test_manual_landmark_envelope_expands_every_object_crop():
    from interactive_tools import _expand_paintpoint_entries_for_manual_examples

    frame = np.zeros((500, 700, 3), dtype=np.uint8)
    examples = [
        {
            "frame_index": 10,
            "points": {
                "point1": [470.0, 220.0],
                "point2": [355.0, 385.0],
            },
        }
    ]
    entries = [
        {
            "raw_frame_idx": 10,
            "bbox": [337.0, 168.0, 477.0, 256.0],
            "crop": frame[154:270, 323:491].copy(),
            "transform": {"crop_x1": 323, "crop_y1": 154, "crop_x2": 491, "crop_y2": 270},
        }
    ]

    expanded = _expand_paintpoint_entries_for_manual_examples(
        examples,
        entries,
        {10: frame},
        point_labels=["point1", "point2"],
        object_name="animal1",
    )

    transform = expanded[0]["transform"]
    assert expanded[0]["manual_context_fraction"] > 0.9
    assert transform["crop_x1"] <= 355 < transform["crop_x2"]
    assert transform["crop_y1"] <= 385 < transform["crop_y2"]


def test_segment_objects_batch_extracts_white_silhouette_bboxes(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls: list[str] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append(prompt)
        out = Image.new("RGB", image.size, (0, 0, 0))
        draw = ImageDraw.Draw(out)
        for panel_idx in range(3):
            col = panel_idx % grounder.montage_cols
            row = panel_idx // grounder.montage_cols
            x0 = col * grounder.montage_tile_size
            y0 = row * grounder.montage_tile_size
            draw.rectangle((x0 + 10, y0 + 12, x0 + 30, y0 + 34), fill=(255, 255, 255))
        return out

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]

    objects_by_frame = grounder.segment_objects_batch(frames, "the black subject", expected_count=1)

    assert len(objects_by_frame) == 3
    assert len(calls) == 1
    assert "silhouette" in calls[0].lower()
    for objects in objects_by_frame:
        assert len(objects) == 1
        obj = objects[0]
        np.testing.assert_allclose(obj["bbox"], [10.0, 12.0, 31.0, 35.0], atol=1.5)
        assert obj["mask"].shape == (64, 64)
        assert obj["mask"].dtype == np.uint8
        assert obj["mask"].sum() > 0


def test_segment_objects_batch_keeps_tiny_distant_silhouette(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 1
    grounder.montage_cols = 1
    grounder.montage_tile_size = 180
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def fake_edit(image: Image.Image, prompt: str):
        out = Image.new("RGB", image.size, (0, 0, 0))
        draw = ImageDraw.Draw(out)
        draw.rectangle((88, 88, 90, 90), fill=(255, 255, 255))
        return out

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    objects_by_frame = grounder.segment_objects_batch([frame], "the distant skier", expected_count=1)

    assert len(objects_by_frame) == 1
    assert len(objects_by_frame[0]) == 1
    obj = objects_by_frame[0][0]
    assert obj["mask"].shape == (1080, 1920)
    assert obj["mask"].sum() > 0
    assert np.isfinite(np.asarray(obj["bbox"], dtype=np.float32)).all()


def test_segment_objects_batch_bbox_preserves_thin_connected_appendage(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 4
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    def fake_edit(image: Image.Image, prompt: str):
        out = Image.new("RGB", image.size, (0, 0, 0))
        draw = ImageDraw.Draw(out)
        x0 = 0
        y0 = 0
        draw.rectangle((x0 + 30, y0 + 24, x0 + 50, y0 + 44), fill=(255, 255, 255))
        draw.line((x0 + 10, y0 + 34, x0 + 30, y0 + 34), fill=(255, 255, 255), width=1)
        return out

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    objects_by_frame = grounder.segment_objects_batch([frame], "the mouse", expected_count=1)

    assert len(objects_by_frame) == 1
    assert len(objects_by_frame[0]) == 1
    obj = objects_by_frame[0][0]
    np.testing.assert_allclose(obj["bbox"], [10.0, 24.0, 51.0, 45.0], atol=1.5)
    assert obj["mask"][:, 10:30].sum() > 0


def test_object_localization_prompts_allow_absent_objects():
    grounder = PaintPointGrounder(api_key="x")

    segmentation_prompt = grounder._build_segmentation_prompt("the mouse", 2, 1)
    bbox_prompt = grounder._build_bbox_prompt("the mouse", 2, 1)

    for prompt in [segmentation_prompt, bbox_prompt]:
        lower = prompt.lower()
        assert "up to 1" in lower
        assert "clearly visible" in lower
        assert "no matching" in lower
        assert "exactly 1 visible" not in lower

    assert "leave that panel entirely black" in segmentation_prompt
    assert '"objects":[]' in bbox_prompt.replace(" ", "")


def test_segment_objects_batch_keeps_absent_frames_empty(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 2
    grounder.montage_cols = 2
    grounder.montage_tile_size = 64
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls: list[str] = []

    def fake_edit(image: Image.Image, prompt: str):
        calls.append(prompt)
        return Image.new("RGB", image.size, (0, 0, 0))

    monkeypatch.setattr(grounder, "_edit_with_fallback", fake_edit)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(2)]

    objects_by_frame = grounder.segment_objects_batch(frames, "the absent mouse", expected_count=1)

    assert objects_by_frame == [[], []]
    assert len(calls) == 1
    assert "up to 1" in calls[0].lower()
    assert "leave that panel entirely black" in calls[0]


def test_detect_object_bboxes_batch_maps_normalized_montage_boxes(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 2
    grounder.montage_cols = 2
    grounder.montage_tile_size = 100
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)

    calls = []

    def fake_generate_text(image, prompt):
        calls.append((image.size, prompt))
        return """
        {
          "panels": [
            {"panel": "P01", "objects": [{"box_2d": [359.375, 57.6923, 593.75, 153.8462]}]},
            {"panel": "P02", "objects": [{"box_2d": [281.25, 605.7692, 515.625, 798.0769]}]}
          ]
        }
        """

    monkeypatch.setattr(grounder, "_generate_text", fake_generate_text)

    frames = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.uint8),
    ]
    objects_by_frame = grounder.detect_object_bboxes_batch(frames, "the object")

    assert len(calls) == 1
    assert calls[0][0] == (208, 128)
    assert "Return only JSON" in calls[0][1]
    assert len(objects_by_frame) == 2
    np.testing.assert_allclose(objects_by_frame[0][0]["bbox"], [10.0, 20.0, 30.0, 50.0], atol=1.0)
    np.testing.assert_allclose(objects_by_frame[1][0]["bbox"], [20.0, 10.0, 60.0, 40.0], atol=1.0)
    assert objects_by_frame[0][0]["mask"].shape == (100, 100)
    assert objects_by_frame[0][0]["source"] == "paintpoint_direct_bbox"
    assert int(objects_by_frame[0][0]["mask"].sum()) > 0


def test_detect_object_bboxes_batch_keeps_absent_frames_empty(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 2
    grounder.montage_cols = 2
    grounder.montage_tile_size = 100
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    calls: list[str] = []

    def fake_generate_text(image, prompt):
        calls.append(prompt)
        return """
        {
          "panels": [
            {"panel": "P01", "objects": []},
            {"panel": "P02", "objects": []}
          ]
        }
        """

    monkeypatch.setattr(grounder, "_generate_text", fake_generate_text)
    frames = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.uint8),
    ]

    objects_by_frame = grounder.detect_object_bboxes_batch(frames, "the absent object")

    assert objects_by_frame == [[], []]
    assert len(calls) == 1
    assert "up to 1" in calls[0].lower()
    assert '"objects":[]' in calls[0].replace(" ", "")


def test_detect_object_bboxes_batch_skips_unparseable_chunk(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 2
    grounder.montage_cols = 2
    grounder.montage_tile_size = 100
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    good = """{"panels": [{"panel": "P01", "objects": [{"box_2d": [359.375, 57.6923, 593.75, 153.8462]}]},
                         {"panel": "P02", "objects": []}]}"""
    truncated = '{"panels": [{"panel": "P01", "objects": [{"box_2d": [100, 1'

    replies = [good, truncated]
    calls = []

    def fake_generate_text(image, prompt):
        calls.append(prompt)
        return replies[len(calls) - 1]

    monkeypatch.setattr(grounder, "_batch_worker_count", lambda n: 1)
    monkeypatch.setattr(grounder, "_generate_text", fake_generate_text)
    frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(4)]

    objects_by_frame = grounder.detect_object_bboxes_batch(frames, "the object")

    assert len(calls) == 2
    assert len(objects_by_frame) == 4
    np.testing.assert_allclose(objects_by_frame[0][0]["bbox"], [10.0, 20.0, 30.0, 50.0], atol=1.0)
    assert objects_by_frame[1] == []
    assert objects_by_frame[2] == [] and objects_by_frame[3] == []


def test_detect_object_bboxes_batch_raises_when_every_chunk_is_unparseable(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder._client = object()
    grounder.montage_chunk_size = 2
    grounder.montage_cols = 2
    grounder.montage_tile_size = 100
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(grounder, "_generate_text", lambda image, prompt: "no boxes here")
    frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(4)]

    with pytest.raises(RuntimeError, match="direct-bbox API calls all failed"):
        grounder.detect_object_bboxes_batch(frames, "the object")


def test_generate_text_requests_json_not_text_modality(monkeypatch):
    grounder = PaintPointGrounder(api_key="x")
    grounder.bbox_model = "gemini-3.1-flash-image"
    monkeypatch.setattr(grounder, "_ensure_loaded", lambda: None)
    captured = {}

    class FakePart:
        @staticmethod
        def from_bytes(data, mime_type):
            captured["part"] = {"data_len": len(data), "mime_type": mime_type}
            return {"mime_type": mime_type}

    class FakeConfig:
        def __init__(self, **kwargs):
            captured["config"] = dict(kwargs)

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents

            class Response:
                text = '{"panels":[]}'
                candidates = []

            return Response()

    class FakeClient:
        models = FakeModels()

    class FakeTypes:
        Part = FakePart
        GenerateContentConfig = FakeConfig

    grounder._client = FakeClient()
    grounder._gtypes = FakeTypes

    text = grounder._generate_text(Image.new("RGB", (10, 10), (0, 0, 0)), "bbox prompt")

    assert text == '{"panels":[]}'
    assert captured["model"] == "gemini-3.1-flash-image"
    assert captured["part"]["mime_type"] == "image/png"
    assert captured["config"]["response_mime_type"] == "application/json"
    assert "response_modalities" not in captured["config"]


def test_video_segmenter_rejects_paintpoint_neurosam_segmentation():
    from tools.interactive.video_segment_tool import VideoSegmenter

    seg = VideoSegmenter.__new__(VideoSegmenter)
    seg.grounding_backend = "paintpoint"
    seg.debug = False

    frames = [np.zeros((50, 100, 3), dtype=np.uint8) for _ in range(3)]
    with pytest.raises(RuntimeError, match="native PaintPoint hybrid mask/bbox"):
        seg.resolve_seed_points_batch(frames, "the black subject", expected_count=2)


class _FakePaintPointGrounder:
    def __init__(self):
        self.calls = []
        self.kwargs = []

    def _ensure_loaded(self):
        pass

    def ground_features_batch(self, frames, targets, target_names=None, examples=None, **kwargs):
        self.calls.append((len(frames), list(targets), list(target_names or []), list(examples or [])))
        self.kwargs.append(dict(kwargs))
        return [
            [np.array([10.0 * (i + 1), 20.0], dtype=np.float32) for i in range(len(targets))] for _ in frames
        ]


def test_grounding_tracking_routes_paintpoint_backend_through_grounder():
    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.grounding_backend = "paintpoint"
    tracker.use_superresolution_for_grounding = False
    tracker.superres_helper = None
    tracker.paintpoint_use_manual_examples = False
    tracker.paintpoint_manual_examples = []
    tracker.paintpoint_grounder = _FakePaintPointGrounder()

    frames = [np.zeros((50, 100, 3), dtype=np.uint8), np.zeros((50, 100, 3), dtype=np.uint8)]
    feature_tuples = [("nose", "the subject nose"), ("tail_base", "the tail base")]
    points_list = tracker._ground_standard_frames(frames, feature_tuples)

    assert tracker.paintpoint_grounder.calls == [
        (2, ["the subject nose", "the tail base"], ["nose", "tail_base"], [])
    ]
    assert len(points_list) == 2
    assert points_list[0][0] == ("nose", [10.0, 20.0])
    assert points_list[0][1] == ("tail_base", [20.0, 20.0])


def test_grounding_tracking_passes_paintpoint_manual_examples_to_grounder():
    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.grounding_backend = "paintpoint"
    tracker.use_superresolution_for_grounding = False
    tracker.superres_helper = None
    examples = [{"image_bgr": np.zeros((50, 100, 3), dtype=np.uint8), "points": {"nose": [10, 20]}}]
    tracker.paintpoint_use_manual_examples = True
    tracker.paintpoint_manual_examples = examples
    tracker.paintpoint_grounder = _FakePaintPointGrounder()

    frames = [np.zeros((50, 100, 3), dtype=np.uint8)]
    feature_tuples = [("nose", "the subject nose")]
    tracker._ground_standard_frames(frames, feature_tuples)

    assert tracker.paintpoint_grounder.calls == [(1, ["the subject nose"], ["nose"], examples)]


def test_grounding_tracking_passes_explicit_unordered_groups_to_paintpoint():
    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.grounding_backend = "paintpoint"
    tracker.use_superresolution_for_grounding = False
    tracker.superres_helper = None
    tracker.paintpoint_use_manual_examples = False
    tracker.paintpoint_manual_examples = []
    tracker.paintpoint_grounder = _FakePaintPointGrounder()
    groups = [{"name": "markers", "indices": [0, 1], "labels": ["marker_a", "marker_b"]}]

    frames = [np.zeros((50, 100, 3), dtype=np.uint8)]
    features = [
        ("marker_a", "one matching marker"),
        ("marker_b", "another matching marker"),
    ]
    tracker._ground_standard_frames(frames, features, unordered_groups=groups)

    assert tracker.paintpoint_grounder.kwargs[0]["unordered_groups"] == groups


def test_grounding_tracking_paintpoint_display_name_and_pixel_prompt():
    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.grounding_backend = "paintpoint"
    assert tracker._backend_display_name() == "PaintPoint"
    assert tracker._uses_normalized_coordinate_prompt() is False


def _write_test_video(path, frame_count: int = 5, size: tuple[int, int] = (32, 24)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, size)
    for idx in range(frame_count):
        frame = np.full((size[1], size[0], 3), idx * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_paintpoint_manual_example_request_builds_blank_review(tmp_path):
    from interactive_tools import _maybe_build_paintpoint_manual_example_request

    video_path = tmp_path / "example.mp4"
    _write_test_video(video_path)
    tracker = GroundingTracking.__new__(GroundingTracking)
    tracker.grounding_backend = "paintpoint"
    tracker.paintpoint_use_manual_examples = True
    tracker.paintpoint_manual_example_count = 1
    tracker.get_label_color_map = GroundingTracking.get_label_color_map.__get__(tracker, GroundingTracking)
    analysis_data = {"long_term_memory_dir": str(tmp_path / "ltm"), "target_anchor_count": 7}
    tracking_objects = [
        {
            "name": "mouse",
            "phrase": "the mouse",
            "keypoints": [{"name": "nose"}, {"name": "tail_base"}],
        }
    ]

    request = _maybe_build_paintpoint_manual_example_request(
        analysis_data=analysis_data,
        tracker=tracker,
        video_path=str(video_path),
        tracking_objects=tracking_objects,
        original_tracking_request={"tracking_objects": tracking_objects},
    )

    assert request["mode"] == "paintpoint_manual_examples"
    assert request["anchor_review_required"] is True
    entry = request["entries"][0]
    assert entry["label_order"] == ["nose", "tail_base"]
    assert entry["sampled_frame_indices"] == [2]
    coords = np.load(entry["anchor_coords_path"])
    assert coords.shape == (5, 4)
    assert np.isnan(coords).all()


def test_paintpoint_manual_examples_from_review_decodes_points_and_aliases(tmp_path):
    from interactive_tools import _paintpoint_manual_examples_from_review

    video_path = tmp_path / "example.mp4"
    _write_test_video(video_path)
    coords = np.full((5, 2), np.nan, dtype=np.float32)
    coords[2] = [11.0, 13.0]
    reviewed_path = tmp_path / "reviewed.npy"
    np.save(reviewed_path, coords)
    request = {
        "mode": "paintpoint_manual_examples",
        "raw_video_path": str(video_path),
        "tracking_objects": [
            {
                "name": "mouse",
                "phrase": "the mouse",
                "keypoints": [{"name": "nose"}],
            }
        ],
        "entries": [
            {
                "video_path": str(video_path),
                "reviewed_anchor_path": str(reviewed_path),
                "label_order": ["mouse_nose"],
                "sampled_frame_indices": [2],
            }
        ],
    }

    examples = _paintpoint_manual_examples_from_review(request)

    assert len(examples) == 1
    assert examples[0]["frame_index"] == 2
    assert examples[0]["image_bgr"].shape[:2] == (24, 32)
    assert examples[0]["points"]["mouse_nose"] == [11.0, 13.0]
    assert examples[0]["points"]["nose"] == [11.0, 13.0]
