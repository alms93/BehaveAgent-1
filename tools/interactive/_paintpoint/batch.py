"""Run the coarse and refinement passes of one PaintPoint request."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from core.tracking_progress import tracking_diagnostic

if TYPE_CHECKING:
    from tools.interactive.paintpoint_grounder import PaintPointGrounder


class HybridBatch:
    """Keep the frame and target indices stable across chunks and optional refinement."""

    def __init__(
        self,
        grounder: PaintPointGrounder,
        frames: list[np.ndarray],
        units: list[dict],
        targets: list[str],
        labels: list[str],
        region_modes: list[str],
        input_layout: str,
    ):
        self.grounder = grounder
        self.frames = frames
        self.units = units
        self.targets = targets
        self.labels = labels
        self.region_modes = region_modes
        self.input_layout = input_layout
        self.results: list[list[dict | None]] = [[None] * len(targets) for _ in frames]

    def run(self, refinement_frames, refinement_origins) -> list[list[dict | None]]:
        full_frames = [
            {"image_bgr": frame, "source_origin_xy": [0.0, 0.0], "frame_index": i}
            for i, frame in enumerate(self.frames)
        ]
        self._run_pass((full_frames for _ in self.units), refinement=False)
        crops = (self._refinement_items(unit, refinement_frames, refinement_origins) for unit in self.units)
        self._run_pass(crops, refinement=True)
        return self.results

    def _refinement_items(self, unit, refinement_frames, refinement_origins):
        items = []
        for frame_idx, row in enumerate(self.results):
            annotations = [row[index] for index in unit["indices"]]
            if not any(isinstance(annotation, dict) for annotation in annotations):
                continue
            item = self.grounder._hybrid_group_refinement_crop_item(
                self.frames,
                frame_idx,
                annotations,
                refinement_frames_bgr=refinement_frames,
                refinement_origins_xy=refinement_origins,
                region_mode=unit["region_mode"],
            )
            if item is not None:
                items.append(item)
        return items

    def _canvas(self, chunk, *, refinement):
        if self.input_layout == "single_image":
            return self.grounder._build_single_image_canvas(
                chunk[0],
                minimum_short_side=self.grounder.refinement_montage_tile_size if refinement else None,
            )
        if refinement:
            return self.grounder._build_hybrid_refinement_montage(chunk)
        return self.grounder._build_montage(chunk)

    def _prompt(self, unit: dict, count: int, *, refinement: bool) -> str:
        if unit["unordered_group"]:
            return self.grounder._build_hybrid_unordered_prompt(
                unit["targets"],
                count,
                refinement=refinement,
                group_name=unit["unordered_group"]["name"],
            )
        return self.grounder._build_hybrid_prompt(
            unit["target"],
            count,
            refinement=refinement,
            region_mode=unit["region_mode"],
            region_target=unit["region_target"],
            input_layout=self.input_layout,
        )

    def _jobs(self, batches: Iterable[list[dict]], *, refinement: bool) -> list[dict]:
        size = self.grounder.refinement_montage_chunk_size if refinement else self.grounder.montage_chunk_size
        size = 1 if self.input_layout == "single_image" else max(1, int(size))
        jobs = []
        for unit_index, (unit, items) in enumerate(zip(self.units, batches, strict=True)):
            for chunk_idx, start in enumerate(range(0, len(items), size), start=1):
                montage, records = self._canvas(items[start : start + size], refinement=refinement)
                jobs.append(
                    {
                        "unit_index": unit_index,
                        **unit,
                        "chunk_idx": chunk_idx,
                        "montage": montage,
                        "records": records,
                        "prompt": self._prompt(unit, len(records), refinement=refinement),
                    }
                )
        return jobs

    def _run_pass(self, batches: Iterable[list[dict]], *, refinement: bool) -> None:
        jobs = self._jobs(batches, refinement=refinement)
        completed = self.grounder._run_api_jobs(
            jobs, lambda job: self.grounder._edit_with_fallback(job["montage"], job["prompt"])
        )
        failures = {}
        successes = set()
        step = "refinement" if refinement else "coarse grounding"
        for job, (output, error) in zip(jobs, completed, strict=True):
            index = job["unit_index"]
            if error is not None:
                failures.setdefault(index, error)
                tracking_diagnostic(
                    f"[PaintPoint] hybrid {step} failed for {job['target']!r}: {type(error).__name__}: {error}"
                )
                continue
            successes.add(index)
            self._decode_job(job, output, refinement=refinement)

        for index, error in failures.items():
            if index in successes:
                continue
            target = self.units[index]["target"]
            if not refinement:
                raise RuntimeError(
                    f"PaintPoint hybrid coarse API calls all failed for {target!r}: {type(error).__name__}: {error}"
                ) from error
            tracking_diagnostic(
                "[PaintPoint] all hybrid refinement API calls failed for "
                f"{target!r}; retaining valid coarse annotations: {type(error).__name__}: {error}"
            )

    def _decode_job(self, job: dict, output, *, refinement: bool) -> None:
        records = job["records"]
        if job["unordered_group"]:
            annotations = self.grounder._extract_hybrid_unordered_annotations(
                output, job["montage"], records, expected_count=len(job["indices"])
            )
        else:
            annotations = self.grounder._extract_hybrid_annotations(
                output, job["montage"], records, require_linked_region=True, region_mode=job["region_mode"]
            )
        for record, value in zip(records, annotations):
            panel = value if isinstance(value, list) else [value]
            for target_idx, annotation in zip(job["indices"], panel):
                if isinstance(annotation, dict):
                    self._record(
                        job, int(record["frame_index"]), target_idx, annotation, refinement=refinement
                    )

        stage = "refined" if refinement else "coarse"
        directory = "stage3_refined_hybrid" if refinement else "stage2_coarse_hybrid"
        self.grounder._save_hybrid_stage_artifacts(
            [directory, job["target_label"], f"chunk_{job['chunk_idx']:02d}"],
            f"{stage}_{job['target_label']}",
            montage=job["montage"],
            prompt=job["prompt"],
            gemini_output=output,
            records=records,
            annotations=annotations,
            target=job["target"],
            target_label=job["target_label"],
            stage=f"{stage}_hybrid",
            unordered_group=job["unordered_group"],
        )

    def _record(
        self, job: dict, frame_idx: int, target_idx: int, annotation: dict, *, refinement: bool
    ) -> None:
        # Keep the first estimate until its replacement passes the spatial checks.
        if refinement:
            coarse = self.results[frame_idx][target_idx]
            validation = self.grounder._hybrid_refinement_validation(
                coarse, annotation, region_mode=job["region_mode"]
            )
            annotation["refinement_validation"] = validation
            if not (annotation.get("valid") and validation.get("accepted")):
                if coarse is not None:
                    annotation["retained_coarse_point"] = coarse.get("point")
                if annotation.get("valid"):
                    tracking_diagnostic(
                        "[PaintPoint] rejected inconsistent refinement for "
                        f"{self.targets[target_idx]!r} on frame {frame_idx}: {validation.get('reason')}"
                    )
                return
            if annotation.get("point") is None or not isinstance(annotation.get("region"), dict):
                return
        elif not annotation.get("valid"):
            return

        self.results[frame_idx][target_idx] = {
            **annotation,
            "point": np.asarray(annotation["point"], dtype=np.float32),
            "target": self.targets[target_idx],
            "target_label": self.labels[target_idx],
            "region_mode": job["region_mode"] if refinement else self.region_modes[target_idx],
            "unordered_group": job["unordered_group"],
            "grounding_stage": "refined_hybrid" if refinement else "coarse_hybrid",
            "refinement_status": "accepted" if refinement else "unavailable_or_rejected_kept_coarse",
        }
