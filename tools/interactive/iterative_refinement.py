"""Score uncertain frames, collect corrections and continue staged pose refinement."""

import math
import os

import cv2
import numpy as np

from core.cancellation import raise_if_cancelled
from core.file_store import atomic_save_array, atomic_write_json
from core.tracking_progress import (
    emit_tracking_progress,
    tracking_diagnostic,
)
from core.tracking_schema import (
    attach_tracking_group_completion,
    load_tracking_confidence,
    refinement_group_completion,
    tracking_confidence_metadata,
)
from core.video_io import video_capture
from tools.interactive.grounding_common import (
    normalize_feature_name,
)
from tools.interactive.overlay_style import point_overlay_style


class IterativeRefinementMixin:
    def _decode_specific_video_frames(self, video_path: str, frame_indices: list[int]) -> list[np.ndarray]:
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return []
            frames: list[np.ndarray] = []
            for frame_idx in frame_indices:
                raise_if_cancelled()
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
                else:
                    frames.append(None)
        return frames

    @staticmethod
    def _refinement_objects(phase: dict, n_labels: int):
        """Enumerate each instance in merged coordinates, with its local schema."""
        groups = phase.get("training_groups") or [phase]
        for group in groups:
            if len(groups) == 1 and group is not phase:
                group = {**phase, **group}
            start = int(group.get("col_start", 0)) // 2
            end = int(group.get("col_end", 2 * n_labels)) // 2
            count = max(1, int(group.get("n_instances") or 1))
            if not 0 <= start < end <= n_labels:
                raise ValueError("Training group falls outside the refinement labels.")
            if (end - start) % count:
                count = 1
            size = (end - start) // count
            for offset in range(start, end, size):
                yield list(range(offset, offset + size)), group.get("unordered_keypoint_groups") or []

    def _groups_for_refinement_phase(self, phase: dict, n_labels: int) -> list[list[int]]:
        return [indices for indices, _ in self._refinement_objects(phase, n_labels)]

    def _refinement_grounding_groups(self, phase: dict) -> list[dict]:
        """The grounding prompt indexes the entire request. Each model indexes one object."""
        labels = phase["label_order"]
        groups = []
        for indices, local in self._refinement_objects(phase, len(labels)):
            for declaration in local:
                if not isinstance(declaration, dict):
                    continue
                members = [int(i) for i in declaration.get("indices") or []]
                if len(members) >= 2 and all(0 <= i < len(indices) for i in members):
                    groups.append({**declaration, "indices": [indices[i] for i in members]})
        return groups

    def _track_refinement_phase(self, phase: dict) -> dict:
        if len(phase.get("training_groups") or []) > 1:
            result = self._continue_grouped_tracking_from_review_bundle(phase)
            current = result.get("group_completion")
        else:
            result = self._continue_prepared_tracking(phase)
            current = None
        previous = phase.get("group_completion")
        if previous:
            completion = refinement_group_completion(previous, current, result.get("error"))
            attach_tracking_group_completion(result, completion)
        return result

    def _refinement_group_centers(self, coords: np.ndarray, groups: list[list[int]]) -> np.ndarray:
        n_frames = int(coords.shape[0])
        centers = np.full((n_frames, len(groups), 2), np.nan, dtype=np.float32)
        for frame_idx in range(n_frames):
            for group_idx, group in enumerate(groups):
                pts = coords[frame_idx, group]
                valid = np.isfinite(pts).all(axis=1)
                if np.any(valid):
                    centers[frame_idx, group_idx] = np.nanmean(pts[valid], axis=0)
        return centers

    def _load_prepared_confidence(
        self, prepared_data: dict, n_frames: int, n_labels: int
    ) -> np.ndarray | None:
        labels = list(prepared_data["label_order"])
        if len(labels) != n_labels:
            raise ValueError("Prepared tracking label count does not match coordinates.")
        info = tracking_confidence_metadata({**prepared_data, "labels": labels})
        return load_tracking_confidence(
            info.get("confidence_path"),
            n_frames=n_frames,
            labels=labels,
            confidence_labels=info.get("confidence_labels"),
        )

    @staticmethod
    def _normalize_iterative_refinement_state(state: dict | None) -> dict:
        normalized = dict(state or {})
        normalized["max_rounds"] = max(0, min(3, int(normalized.get("max_rounds", 0) or 0)))
        legacy_completed = max(0, int(normalized.get("completed_rounds", 0) or 0))
        has_stage_counts = (
            "completed_detector_rounds" in normalized or "completed_keypoint_rounds" in normalized
        )
        normalized["completed_detector_rounds"] = max(
            legacy_completed if not has_stage_counts else 0,
            int(normalized.get("completed_detector_rounds", 0) or 0),
        )
        normalized["completed_keypoint_rounds"] = max(
            0, int(normalized.get("completed_keypoint_rounds", 0) or 0)
        )
        normalized["completed_rounds"] = int(normalized["completed_detector_rounds"]) + int(
            normalized["completed_keypoint_rounds"]
        )
        stage = str(normalized.get("selection_stage") or normalized.get("stage") or "").strip().lower()
        if stage in {"crop", "crop_pose", "pose"}:
            stage = "keypoint"
        if stage not in {"detector", "keypoint", "complete"}:
            stage = "detector"
        normalized["selection_stage"] = stage
        return normalized

    @classmethod
    def _active_iterative_refinement_stage(cls, state: dict | None) -> str:
        normalized = cls._normalize_iterative_refinement_state(state)
        max_rounds = int(normalized.get("max_rounds", 0) or 0)
        if max_rounds <= 0 or not bool(normalized.get("enabled", False)):
            return "complete"
        detector_done = int(normalized.get("completed_detector_rounds", 0) or 0)
        if detector_done < max_rounds:
            return "detector"
        keypoint_done = int(normalized.get("completed_keypoint_rounds", 0) or 0)
        if keypoint_done < max_rounds:
            return "keypoint"
        return "complete"

    @classmethod
    def _advance_iterative_refinement_state(
        cls, state: dict | None, completed_stage: str, round_index: int
    ) -> dict:
        next_state = cls._normalize_iterative_refinement_state(state)
        stage = "keypoint" if str(completed_stage).strip().lower() == "keypoint" else "detector"
        if stage == "keypoint":
            next_state["completed_keypoint_rounds"] = max(
                int(next_state.get("completed_keypoint_rounds", 0) or 0),
                int(round_index),
            )
        else:
            next_state["completed_detector_rounds"] = max(
                int(next_state.get("completed_detector_rounds", 0) or 0),
                int(round_index),
            )
        next_state["completed_rounds"] = int(next_state.get("completed_detector_rounds", 0) or 0) + int(
            next_state.get("completed_keypoint_rounds", 0) or 0
        )
        next_state.pop("pending_round", None)
        next_state.pop("pending_stage", None)
        next_stage = cls._active_iterative_refinement_stage(next_state)
        if next_stage == "complete":
            next_state["enabled"] = False
            next_state["selection_stage"] = "complete"
        else:
            next_state["enabled"] = True
            next_state["selection_stage"] = next_stage
        return next_state

    @classmethod
    def _iterative_refinement_detector_only_for_state(cls, state: dict | None) -> bool:
        return cls._active_iterative_refinement_stage(state) == "detector"

    def _continue_after_empty_iterative_refinement_stage(
        self,
        prepared_data: dict,
        state: dict,
        stage: str,
        round_index: int,
        output_path=None,
    ) -> dict:
        next_state = self._advance_iterative_refinement_state(state, stage, round_index)
        if not bool(next_state.get("enabled", False)):
            phase = dict(prepared_data)
            phase["iterative_refinement_state"] = next_state
            return self._finalize_after_iterative_refinement(phase, output_path=output_path)
        phase = dict(prepared_data)
        phase["iterative_refinement_state"] = next_state
        phase["behaveagent_detector_only"] = self._iterative_refinement_detector_only_for_state(next_state)
        prepared = self._track_refinement_phase(phase)
        if prepared.get("error"):
            return prepared
        return self.continue_or_request_iterative_refinement(prepared, output_path=output_path)

    def _select_iterative_refinement_frames(self, prepared_data: dict, count: int) -> list[int]:
        label_order = list(prepared_data.get("label_order", []))
        raw_coords = np.asarray(prepared_data.get("raw_coords"), dtype=np.float32)
        anchor_coords = np.asarray(prepared_data.get("anchor_coords"), dtype=np.float32)
        if raw_coords.ndim != 2 or not label_order or raw_coords.shape[1] != len(label_order) * 2:
            return []
        n_frames = raw_coords.shape[0]
        coords = raw_coords.reshape(n_frames, len(label_order), 2)
        groups = self._groups_for_refinement_phase(prepared_data, len(label_order))
        centers = self._refinement_group_centers(coords, groups)
        confidence = self._load_prepared_confidence(prepared_data, n_frames, len(label_order))
        state = dict(prepared_data.get("iterative_refinement_state") or {})
        dense_info = prepared_data.get("dense_tracking") or {}
        selection_stage = str(state.get("selection_stage") or state.get("stage") or "").strip().lower()
        if selection_stage not in {"detector", "keypoint"}:
            selection_stage = (
                "keypoint"
                if dense_info.get("detector_only") is False and confidence is not None
                else "detector"
            )

        anchored = np.zeros(n_frames, dtype=bool)
        if anchor_coords.ndim == 2 and anchor_coords.shape[0] == n_frames:
            finite_pairs = np.isfinite(anchor_coords.reshape(n_frames, -1, 2)).all(axis=2)
            anchored = np.any(finite_pairs, axis=1)

        history = set(
            int(v)
            for v in (prepared_data.get("iterative_refinement_state") or {}).get("selected_frame_history", [])
            if str(v).strip()
        )
        has_inference_scope = "stream_inference_frame_indices" in dense_info
        inferred_frames = dense_info.get("stream_inference_frame_indices") or []
        if has_inference_scope:
            candidate_frames = sorted(
                {
                    int(value)
                    for value in inferred_frames
                    if isinstance(value, (int, np.integer)) or str(value).strip().lstrip("-").isdigit()
                }
            )
            candidate_frames = [frame_idx for frame_idx in candidate_frames if 0 <= frame_idx < n_frames]
        else:
            candidate_frames = list(range(n_frames))
        candidate_neighbors = {
            frame_idx: (
                candidate_frames[pos - 1] if pos > 0 else None,
                candidate_frames[pos + 1] if pos + 1 < len(candidate_frames) else None,
            )
            for pos, frame_idx in enumerate(candidate_frames)
        }

        frame_h = frame_w = 0
        video_path = prepared_data.get("video_path")
        if video_path:
            with video_capture(video_path) as cap:
                frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        diag = (
            math.sqrt(float(frame_w * frame_w + frame_h * frame_h)) if frame_w > 0 and frame_h > 0 else 1000.0
        )

        object_boxes = None
        box_path = prepared_data.get("object_boxes_path")
        if box_path and os.path.exists(box_path):
            try:
                object_boxes = np.load(box_path).astype(np.float32)
            except Exception:
                object_boxes = None
        size_samples: list[float] = []
        if object_boxes is not None and object_boxes.ndim == 3 and object_boxes.shape[0] == n_frames:
            widths = object_boxes[..., 2] - object_boxes[..., 0]
            heights = object_boxes[..., 3] - object_boxes[..., 1]
            side = np.maximum(widths, heights)
            valid_side = side[np.isfinite(side) & (side > 1.0)]
            size_samples = [float(v) for v in valid_side.tolist()]
        object_scale = float(np.median(size_samples)) if size_samples else max(20.0, diag * 0.05)

        score_records: list[dict] = []
        for frame_idx in candidate_frames:
            if anchored[frame_idx] or frame_idx in history:
                continue
            frame_centers = centers[frame_idx]
            valid_centers = np.isfinite(frame_centers).all(axis=1)
            n_valid = int(valid_centers.sum())
            n_groups = max(1, len(groups))
            missing_score = float(n_groups - n_valid) / float(n_groups)

            close_score = 0.0
            min_dist = float("nan")
            if n_valid >= 2:
                pts = frame_centers[valid_centers]
                min_dist = float("inf")
                for i in range(len(pts)):
                    for j in range(i + 1, len(pts)):
                        min_dist = min(min_dist, float(np.linalg.norm(pts[i] - pts[j])))
                if np.isfinite(min_dist):
                    close_score = max(0.0, (object_scale * 1.4 - min_dist) / max(object_scale * 1.4, 1.0))

            conf_score = 0.0
            mean_conf = float("nan")
            if confidence is not None and frame_idx < confidence.shape[0]:
                conf = confidence[frame_idx]
                finite_conf = conf[np.isfinite(conf)]
                if finite_conf.size:
                    mean_conf = float(np.nanmean(finite_conf))
                    conf_score = max(0.0, (0.35 - mean_conf) / 0.35)

            jump_score = 0.0
            max_jump = float("nan")
            previous_frame, next_frame = candidate_neighbors.get(frame_idx, (None, None))
            if previous_frame is not None or next_frame is not None:
                jumps = []
                for group_idx in range(len(groups)):
                    cur = frame_centers[group_idx]
                    if not np.isfinite(cur).all():
                        continue
                    for neighbor_frame in (previous_frame, next_frame):
                        if neighbor_frame is None:
                            continue
                        other = centers[neighbor_frame, group_idx]
                        if np.isfinite(other).all():
                            frame_gap = max(1, abs(int(frame_idx) - int(neighbor_frame)))
                            jumps.append(float(np.linalg.norm(cur - other)) / float(frame_gap))
                if jumps:
                    max_jump = float(max(jumps))
                    jump_score = min(1.0, max_jump / max(object_scale * 1.5, 1.0))

            keypoint_missing_score = 0.0
            keypoint_conf_score = 0.0
            keypoint_jump_score = 0.0
            keypoint_collapse_score = 0.0
            if selection_stage == "keypoint":
                finite_keypoints = np.isfinite(coords[frame_idx]).all(axis=1)
                keypoint_missing_score = float(len(label_order) - int(finite_keypoints.sum())) / float(
                    max(1, len(label_order))
                )
                if confidence is not None and frame_idx < confidence.shape[0]:
                    conf = confidence[frame_idx]
                    finite_conf = conf[np.isfinite(conf)]
                    if finite_conf.size:
                        mean_keypoint_conf = float(np.nanmean(finite_conf))
                        keypoint_conf_score = max(0.0, (0.55 - mean_keypoint_conf) / 0.55)
                        weak = np.zeros(len(label_order), dtype=bool)
                        limit = min(len(label_order), int(conf.shape[0]))
                        weak[:limit] = (~np.isfinite(conf[:limit])) | (conf[:limit] < 0.35)
                        keypoint_missing_score = max(
                            keypoint_missing_score,
                            float(int(weak.sum())) / float(max(1, len(label_order))),
                        )
                if previous_frame is not None or next_frame is not None:
                    jumps = []
                    for label_idx in range(len(label_order)):
                        cur = coords[frame_idx, label_idx]
                        if not np.isfinite(cur).all():
                            continue
                        for neighbor_frame in (previous_frame, next_frame):
                            if neighbor_frame is None:
                                continue
                            other = coords[neighbor_frame, label_idx]
                            if np.isfinite(other).all():
                                frame_gap = max(1, abs(int(frame_idx) - int(neighbor_frame)))
                                jumps.append(float(np.linalg.norm(cur - other)) / float(frame_gap))
                    if jumps:
                        keypoint_jump_score = min(1.0, float(max(jumps)) / max(object_scale * 1.25, 1.0))
                collapse_scores = []
                for group in groups:
                    pts = coords[frame_idx, group]
                    valid = np.isfinite(pts).all(axis=1)
                    pts = pts[valid]
                    if pts.shape[0] < 2:
                        continue
                    min_pair = float("inf")
                    for i in range(pts.shape[0]):
                        for j in range(i + 1, pts.shape[0]):
                            min_pair = min(min_pair, float(np.linalg.norm(pts[i] - pts[j])))
                    if np.isfinite(min_pair):
                        collapse_scores.append(
                            max(0.0, (object_scale * 0.20 - min_pair) / max(object_scale * 0.20, 1.0))
                        )
                if collapse_scores:
                    keypoint_collapse_score = float(max(collapse_scores))

            if selection_stage == "keypoint":
                score = (
                    1.5 * missing_score
                    + close_score
                    + 2.0 * conf_score
                    + 3.0 * keypoint_conf_score
                    + 2.0 * keypoint_missing_score
                    + 2.0 * keypoint_jump_score
                    + keypoint_collapse_score
                )
            else:
                score = 4.0 * missing_score + 3.0 * close_score + 2.0 * conf_score + jump_score
            if score > 0.02:
                score_records.append(
                    {
                        "frame_idx": int(frame_idx),
                        "score": float(score),
                        "selection_stage": selection_stage,
                        "missing_score": float(missing_score),
                        "close_score": float(close_score),
                        "confidence_score": float(conf_score),
                        "jump_score": float(jump_score),
                        "keypoint_missing_score": float(keypoint_missing_score),
                        "keypoint_confidence_score": float(keypoint_conf_score),
                        "keypoint_jump_score": float(keypoint_jump_score),
                        "keypoint_collapse_score": float(keypoint_collapse_score),
                        "valid_tracks": int(n_valid),
                        "expected_tracks": int(n_groups),
                        "min_center_distance_px": None if not np.isfinite(min_dist) else float(min_dist),
                        "object_scale_px": float(object_scale),
                        "mean_confidence": None if not np.isfinite(mean_conf) else float(mean_conf),
                        "max_neighbor_jump_px": None if not np.isfinite(max_jump) else float(max_jump),
                        "already_anchored": bool(anchored[frame_idx]),
                    }
                )

        self._last_iterative_refinement_score_records = sorted(
            score_records,
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )
        self._last_iterative_refinement_score_scope = {
            "candidate_frames": int(len(candidate_frames)),
            "total_frames": int(n_frames),
            "source": "inference_frame_indices" if has_inference_scope else "all_frames",
            "stride": int(dense_info.get("stream_inference_stride", 1) or 1),
            "selection_stage": selection_stage,
        }
        if not score_records:
            return []
        target = max(1, int(count))
        min_spacing = max(1, int(n_frames / max(target * 8, 1)))
        selected: list[int] = []
        for record in self._last_iterative_refinement_score_records:
            frame_idx = int(record["frame_idx"])
            if all(abs(frame_idx - prev) >= min_spacing for prev in selected):
                selected.append(frame_idx)
                if len(selected) >= target:
                    break
        if len(selected) < target:
            for record in self._last_iterative_refinement_score_records:
                frame_idx = int(record["frame_idx"])
                if frame_idx not in selected:
                    selected.append(frame_idx)
                    if len(selected) >= target:
                        break
        return sorted(selected)

    def _write_iterative_refinement_debug_report(
        self,
        prepared_data: dict,
        frame_indices: list[int],
        round_index: int,
    ) -> dict:
        if not frame_indices:
            return {}
        if os.environ.get("TRACKING_ITERATIVE_REFINEMENT_DEBUG", "1").strip().lower() in {
            "0",
            "false",
            "off",
            "no",
        }:
            return {}

        root = os.path.join(
            prepared_data["video_dir"],
            f"{prepared_data['artifact_prefix']}_iterative_refinement_debug",
            f"round_{int(round_index):02d}",
        )
        os.makedirs(root, exist_ok=True)

        score_records = list(getattr(self, "_last_iterative_refinement_score_records", []))
        selected_set = {int(v) for v in frame_indices}
        selected_records = [
            {**record, "selected": int(record.get("frame_idx", -1)) in selected_set}
            for record in score_records
            if int(record.get("frame_idx", -1)) in selected_set
        ]
        payload = {
            "round": int(round_index),
            "selected_frames": [int(v) for v in frame_indices],
            "selected_records": selected_records,
            "top_candidate_records": score_records[: max(100, len(frame_indices) * 5)],
            "score_scope": dict(getattr(self, "_last_iterative_refinement_score_scope", {})),
            "score_formula": {
                "detector_total": "4*missing_score + 3*close_score + 2*confidence_score + jump_score",
                "keypoint_total": (
                    "1.5*missing_score + close_score + 2*confidence_score + "
                    "3*keypoint_confidence_score + 2*keypoint_missing_score + "
                    "2*keypoint_jump_score + keypoint_collapse_score"
                ),
                "missing_score": "fraction of expected tracks missing in the linked output",
                "close_score": "higher when predicted object centers are closer than about 1.4*object_scale",
                "confidence_score": "higher when mean tracker/keypoint confidence is below 0.35",
                "jump_score": "higher when neighboring-frame center motion is large relative to object_scale",
                "keypoint_confidence_score": "keypoint-stage confidence penalty from crop-pose confidence below 0.55",
                "keypoint_missing_score": "keypoint-stage fraction of missing or weak keypoints",
                "keypoint_jump_score": "keypoint-stage per-keypoint temporal jump penalty",
                "keypoint_collapse_score": "keypoint-stage penalty for collapsed keypoints inside one object",
            },
        }
        score_json_path = os.path.join(root, "hard_frame_scores.json")
        atomic_write_json(score_json_path, payload, newline=False)

        sheet_path = self._write_iterative_refinement_score_sheet(
            prepared_data,
            frame_indices,
            selected_records,
            root,
        )
        heatmap_dir = self._write_iterative_refinement_detector_heatmaps(
            prepared_data,
            frame_indices,
            round_index,
            root,
        )
        tracking_diagnostic(
            "[iterative refinement] debug report: "
            f"scores={score_json_path}, sheet={sheet_path or 'none'}, "
            f"heatmaps={heatmap_dir or 'none'}"
        )
        return {
            "debug_dir": root,
            "score_json": score_json_path,
            "score_sheet": sheet_path,
            "heatmap_dir": heatmap_dir,
        }

    def _write_iterative_refinement_score_sheet(
        self,
        prepared_data: dict,
        frame_indices: list[int],
        selected_records: list[dict],
        root: str,
    ) -> str | None:
        label_order = list(prepared_data.get("label_order", []))
        raw_coords = np.asarray(prepared_data.get("raw_coords"), dtype=np.float32)
        if raw_coords.ndim != 2 or not label_order:
            return None
        n_frames = raw_coords.shape[0]
        coords = raw_coords.reshape(n_frames, len(label_order), 2)
        groups = self._groups_for_refinement_phase(prepared_data, len(label_order))
        centers = self._refinement_group_centers(coords, groups)
        frames = self._decode_specific_video_frames(prepared_data["video_path"], frame_indices)
        record_by_frame = {int(item.get("frame_idx", -1)): item for item in selected_records}
        tiles: list[np.ndarray] = []
        palette = [
            (66, 135, 245),
            (66, 220, 100),
            (245, 105, 66),
            (220, 66, 245),
            (245, 215, 66),
            (66, 220, 245),
        ]

        for frame_idx, frame in zip(frame_indices, frames):
            if frame is None:
                continue
            h, w = frame.shape[:2]
            view_scale = min(1.0, 430.0 / max(float(h), float(w), 1.0))
            view_w = max(1, int(round(w * view_scale)))
            view_h = max(1, int(round(h * view_scale)))
            panel = cv2.resize(frame, (view_w, view_h), interpolation=cv2.INTER_LINEAR)
            style = point_overlay_style(panel)
            sx = view_w / max(float(w), 1.0)
            sy = view_h / max(float(h), 1.0)
            valid_centers = []
            if 0 <= int(frame_idx) < centers.shape[0]:
                for group_idx, center in enumerate(centers[int(frame_idx)]):
                    if not np.isfinite(center).all():
                        continue
                    xy = (int(round(float(center[0]) * sx)), int(round(float(center[1]) * sy)))
                    valid_centers.append((group_idx, xy))
                    color = palette[group_idx % len(palette)]
                    cv2.circle(panel, xy, style.ring_radius, color, -1, cv2.LINE_AA)
                    cv2.circle(
                        panel,
                        xy,
                        style.ring_radius + style.line_thickness,
                        (0, 0, 0),
                        style.line_thickness,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        panel,
                        f"T{group_idx}",
                        (xy[0] + style.label_offset, xy[1] - style.core_radius),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        style.font_scale,
                        color,
                        style.text_thickness,
                        cv2.LINE_AA,
                    )
            if len(valid_centers) >= 2:
                best = None
                for i in range(len(valid_centers)):
                    for j in range(i + 1, len(valid_centers)):
                        d = float(
                            np.linalg.norm(np.asarray(valid_centers[i][1]) - np.asarray(valid_centers[j][1]))
                        )
                        if best is None or d < best[0]:
                            best = (d, valid_centers[i][1], valid_centers[j][1])
                if best is not None:
                    cv2.line(panel, best[1], best[2], (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(panel, best[1], best[2], (0, 0, 0), 1, cv2.LINE_AA)

            record = record_by_frame.get(int(frame_idx), {})
            header = np.zeros((96, max(view_w, 430), 3), dtype=np.uint8)
            title = (
                f"f={int(frame_idx)} score={float(record.get('score', 0.0)):.2f} "
                f"close={float(record.get('close_score', 0.0)):.2f} "
                f"missing={float(record.get('missing_score', 0.0)):.2f}"
            )
            line2 = (
                f"conf={float(record.get('confidence_score', 0.0)):.2f} "
                f"jump={float(record.get('jump_score', 0.0)):.2f} "
                f"tracks={int(record.get('valid_tracks', 0))}/{int(record.get('expected_tracks', len(groups)))}"
            )
            min_dist = record.get("min_center_distance_px")
            line3 = (
                f"min_dist={min_dist:.1f}px " if isinstance(min_dist, (int, float)) else "min_dist=none "
            ) + f"scale={float(record.get('object_scale_px', 0.0)):.1f}px"
            cv2.putText(
                header, title[:120], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA
            )
            cv2.putText(
                header, line2[:120], (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 210, 210), 1, cv2.LINE_AA
            )
            cv2.putText(
                header, line3[:120], (8, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 210, 210), 1, cv2.LINE_AA
            )
            if panel.shape[1] < header.shape[1]:
                panel = np.hstack(
                    [panel, np.zeros((panel.shape[0], header.shape[1] - panel.shape[1], 3), dtype=np.uint8)]
                )
            elif header.shape[1] < panel.shape[1]:
                header = np.hstack(
                    [header, np.zeros((header.shape[0], panel.shape[1] - header.shape[1], 3), dtype=np.uint8)]
                )
            tiles.append(np.vstack([header, panel]))

        if not tiles:
            return None
        cols = 2 if len(tiles) > 1 else 1
        tile_h = max(tile.shape[0] for tile in tiles)
        tile_w = max(tile.shape[1] for tile in tiles)
        blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        padded_tiles = []
        for tile in tiles:
            padded = blank.copy()
            padded[: tile.shape[0], : tile.shape[1]] = tile
            padded_tiles.append(padded)
        rows = int(math.ceil(len(padded_tiles) / float(cols)))
        padded_tiles.extend([blank.copy() for _ in range(rows * cols - len(padded_tiles))])
        grid = np.vstack([np.hstack(padded_tiles[row * cols : (row + 1) * cols]) for row in range(rows)])
        out_path = os.path.join(root, "selected_hard_frames_score_sheet.jpg")
        cv2.imwrite(out_path, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return out_path

    def _write_iterative_refinement_detector_heatmaps(
        self,
        prepared_data: dict,
        frame_indices: list[int],
        round_index: int,
        root: str,
    ) -> str | None:
        dense_tracker = getattr(self, "dense_tracker", None)
        if dense_tracker is None or getattr(dense_tracker, "_model", None) is None:
            return None
        heatmap_dir = os.path.join(root, "detector_heatmaps")
        os.makedirs(heatmap_dir, exist_ok=True)
        label_order = list(prepared_data.get("label_order", []))
        groups = self._groups_for_refinement_phase(prepared_data, len(label_order))
        max_objects = max(1, len(groups))
        metadata = {
            "round": int(round_index),
            "frames": [int(v) for v in frame_indices],
            "labels": label_order,
            "max_objects": int(max_objects),
            "legend": "original/candidates, raw center heatmap, normalized center heatmap",
        }
        atomic_write_json(os.path.join(heatmap_dir, "metadata.json"), metadata, newline=False)

        old_state = {
            "enabled": getattr(dense_tracker, "debug_detector_heatmaps_enabled", False),
            "dir": getattr(dense_tracker, "_debug_detector_heatmap_dir", None),
            "count": getattr(dense_tracker, "_debug_detector_heatmap_count", 0),
            "frames": set(getattr(dense_tracker, "_debug_detector_heatmap_frames", set())),
            "limit": getattr(dense_tracker, "debug_detector_heatmap_limit", 0),
            "every": getattr(dense_tracker, "debug_detector_heatmap_every", 0),
        }
        try:
            dense_tracker.debug_detector_heatmaps_enabled = True
            dense_tracker._debug_detector_heatmap_dir = heatmap_dir
            dense_tracker._debug_detector_heatmap_count = 0
            dense_tracker._debug_detector_heatmap_frames = {int(v) for v in frame_indices}
            dense_tracker.debug_detector_heatmap_limit = max(len(frame_indices), 1)
            dense_tracker.debug_detector_heatmap_every = 0
            frames = self._decode_specific_video_frames(prepared_data["video_path"], frame_indices)
            for frame_idx, frame in zip(frame_indices, frames):
                if frame is None:
                    continue
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                dense_tracker._predict_frame(
                    frame_rgb,
                    max_objects=max_objects,
                    proposal_hints=None,
                    frame_idx=int(frame_idx),
                )
        finally:
            dense_tracker.debug_detector_heatmaps_enabled = old_state["enabled"]
            dense_tracker._debug_detector_heatmap_dir = old_state["dir"]
            dense_tracker._debug_detector_heatmap_count = old_state["count"]
            dense_tracker._debug_detector_heatmap_frames = old_state["frames"]
            dense_tracker.debug_detector_heatmap_limit = old_state["limit"]
            dense_tracker.debug_detector_heatmap_every = old_state["every"]
        return heatmap_dir

    def _iterative_refinement_feature_tuples(self, prepared_data: dict) -> list[tuple[str, str]]:
        label_order = [str(label) for label in prepared_data.get("label_order", [])]
        tracking_objects = [
            obj for obj in (prepared_data.get("tracking_objects") or []) if isinstance(obj, dict)
        ]
        descriptions_by_label: dict[str, str] = {}
        ordered_descriptions: list[str] = []
        for obj in tracking_objects:
            object_name = str(obj.get("name") or "").strip()
            for keypoint in obj.get("keypoints") or []:
                if not isinstance(keypoint, dict):
                    continue
                keypoint_name = str(keypoint.get("name") or "keypoint").strip()
                description = str(keypoint.get("description") or keypoint_name).strip()
                full_label = normalize_feature_name(f"{object_name}_{keypoint_name}")
                descriptions_by_label[full_label] = description
                ordered_descriptions.append(description)

        source_labels = [
            str(label)
            for label in ((prepared_data.get("dense_tracking") or {}).get("source_label_order") or [])
        ]
        positional_descriptions = (
            ordered_descriptions if len(ordered_descriptions) == len(label_order) else []
        )
        feature_tuples: list[tuple[str, str]] = []
        for index, label in enumerate(label_order):
            description = descriptions_by_label.get(normalize_feature_name(label))
            if description is None and index < len(source_labels):
                description = descriptions_by_label.get(normalize_feature_name(source_labels[index]))
            if description is None and positional_descriptions:
                description = positional_descriptions[index]
            feature_tuples.append((label, description or label.replace("_", " ")))
        return feature_tuples

    def _build_iterative_refinement_prompt(self, feature_tuples: list[tuple[str, str]]) -> str:
        coord_hint = (
            "Use relative normalized coordinates from 0 to 999. "
            if self._uses_normalized_coordinate_prompt()
            else ""
        )
        lines = [
            "These are difficult tracking frames selected after an initial detector pass.",
            "Use exactly the same keypoint meanings as in the initial grounding anchors.",
            "For each requested label, output ONLY a labeled point tag in the exact format shown.",
            coord_hint
            + "If multiple objects are touching or visually identical, treat labels as tracking slots: place one separate point for each visible instance and do not collapse nearby instances into one point.",
            "Use -1 -1 only when the requested object/keypoint is not visible.",
        ]
        for label, description in feature_tuples:
            normalized = normalize_feature_name(label)
            lines.append(f'<point label="{normalized}">x y</point>  # {description}')
        return "\n".join(lines)

    def _ground_iterative_refinement_anchors(
        self,
        prepared_data: dict,
        frame_indices: list[int],
        round_index: int,
    ) -> str | None:
        label_order = list(prepared_data.get("label_order", []))
        total_frames = int(prepared_data.get("total_frames", 0) or 0)
        if not label_order or total_frames <= 0 or not frame_indices:
            return None
        frames = self._decode_specific_video_frames(prepared_data["video_path"], frame_indices)
        valid_pairs = [(idx, frame) for idx, frame in zip(frame_indices, frames) if frame is not None]
        if not valid_pairs:
            return None
        valid_indices = [int(idx) for idx, _ in valid_pairs]
        valid_frames = [frame for _, frame in valid_pairs]
        feature_tuples = self._iterative_refinement_feature_tuples(prepared_data)
        prompt = self._build_iterative_refinement_prompt(feature_tuples)
        tracking_diagnostic(
            f"[iterative refinement] grounding round {round_index}: "
            f"{len(valid_frames)} hard frame(s), {len(label_order)} label(s)"
        )
        paintpoint_grounder = getattr(self, "paintpoint_grounder", None)
        original_stage_dir = getattr(paintpoint_grounder, "stage_output_dir", None)
        original_save_stages = getattr(paintpoint_grounder, "save_stage_outputs", False)
        isolate_paintpoint_stages = (
            str(getattr(self, "grounding_backend", "")).strip().lower() == "paintpoint"
            and paintpoint_grounder is not None
            and original_stage_dir is not None
        )
        if isolate_paintpoint_stages:
            refinement_state = self._normalize_iterative_refinement_state(
                prepared_data.get("iterative_refinement_state") or {}
            )
            refinement_stage = self._active_iterative_refinement_stage(refinement_state)
            if refinement_stage == "complete":
                refinement_stage = str(refinement_state.get("selection_stage") or "refinement")
            stage_dir = os.path.join(
                os.fspath(original_stage_dir),
                "iterative_refinement",
                str(refinement_stage),
                f"round_{int(round_index):02d}",
            )
            paintpoint_grounder.set_stage_output_dir(stage_dir)
        try:
            points_list = self._ground_standard_frames(
                valid_frames,
                feature_tuples,
                prompt=prompt,
                unordered_groups=self._refinement_grounding_groups(prepared_data),
            )
        finally:
            if isolate_paintpoint_stages:
                paintpoint_grounder.stage_output_dir = original_stage_dir
                paintpoint_grounder.save_stage_outputs = original_save_stages
        refined = np.full((total_frames, len(label_order) * 2), np.nan, dtype=np.float32)
        label_to_idx = {normalize_feature_name(label): i for i, label in enumerate(label_order)}
        grounded_points = 0
        for frame_idx, points in zip(valid_indices, points_list):
            for label, coord in points:
                key = normalize_feature_name(label)
                if key not in label_to_idx:
                    continue
                xy = np.asarray(coord, dtype=np.float32)
                if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy < 0):
                    continue
                col = label_to_idx[key] * 2
                refined[int(frame_idx), col : col + 2] = xy
                grounded_points += 1
        output_path = os.path.join(
            prepared_data["video_dir"],
            f"{prepared_data['artifact_prefix']}_iterative_round{int(round_index)}_anchors.npy",
        )
        atomic_save_array(output_path, refined)
        tracking_diagnostic(
            f"[iterative refinement] round {round_index}: grounded {grounded_points} point(s); "
            f"anchors saved to {output_path}"
        )
        return output_path

    def _iterative_refinement_request(
        self,
        prepared_data: dict,
        refine_anchor_path: str,
        frame_indices: list[int],
        state: dict,
    ) -> dict:
        round_index = int(state.get("pending_round", int(state.get("completed_rounds", 0)) + 1))
        phase = dict(prepared_data)
        phase["review_stage"] = "behaveagent_iterative_refinement"
        phase["anchor_coords_path"] = refine_anchor_path
        phase["anchor_coords"] = None
        phase["sampled_frame_indices"] = [int(v) for v in frame_indices]
        phase["base_anchor_coords_path"] = prepared_data.get("anchor_coords_path")
        phase["base_object_boxes_path"] = prepared_data.get("object_boxes_path")
        phase["base_object_masks_path"] = prepared_data.get("object_masks_path")
        phase["base_sampled_frame_indices"] = [int(v) for v in prepared_data.get("sampled_frame_indices", [])]
        phase["iterative_refinement_state"] = dict(state)
        phase["review_bundle_path"] = self._write_anchor_review_bundle(phase)
        request = {
            "anchor_review_required": True,
            "mode": "behaveagent_iterative_refinement",
            "raw_video_path": prepared_data.get("video_path"),
            "message": (
                f"Iterative tracking refinement round {round_index} is ready for review "
                f"({len(frame_indices)} hard frame(s))."
            ),
            "entries": [
                {
                    "display_name": (
                        f"{os.path.basename(prepared_data.get('video_path', 'video'))} "
                        f"refinement round {round_index}"
                    ),
                    "review_bundle_path": phase["review_bundle_path"],
                    "video_path": prepared_data.get("video_path"),
                    "label_order": list(prepared_data.get("label_order", [])),
                    "sampled_frame_indices": [int(v) for v in frame_indices],
                    "anchor_coords_path": refine_anchor_path,
                    "object_masks_path": prepared_data.get("object_masks_path"),
                    "training_groups": prepared_data.get("training_groups") or [],
                    "n_instances": int(prepared_data.get("n_instances", 1) or 1),
                    "instance_size": int(prepared_data.get("instance_size", 0) or 0),
                    "color_map": prepared_data.get("color_map", {}),
                }
            ],
        }
        if phase.get("group_completion"):
            attach_tracking_group_completion(request, phase["group_completion"])
        return request

    def _merge_iterative_refinement_anchors(
        self,
        bundle: dict,
        reviewed_anchor_path: str | None,
    ) -> tuple[dict, int]:
        base_path = bundle.get("base_anchor_coords_path") or bundle.get("anchor_coords_path")
        refinement_path = reviewed_anchor_path or bundle.get("anchor_coords_path")
        if not base_path or not os.path.exists(base_path):
            raise RuntimeError(f"Base anchors not found for iterative refinement: {base_path}")
        if not refinement_path or not os.path.exists(refinement_path):
            raise RuntimeError(f"Reviewed refinement anchors not found: {refinement_path}")
        base = np.load(base_path).astype(np.float32)
        refinement = np.load(refinement_path).astype(np.float32)
        if base.shape != refinement.shape:
            raise RuntimeError(
                f"Iterative refinement anchor shape mismatch: base={base.shape}, refinement={refinement.shape}"
            )
        merged = base.copy()
        n_labels = len(bundle.get("label_order", []))
        refined_frames: set[int] = set()
        for label_idx in range(n_labels):
            col = label_idx * 2
            valid = np.isfinite(refinement[:, col : col + 2]).all(axis=1)
            valid &= np.all(refinement[:, col : col + 2] >= 0, axis=1)
            if np.any(valid):
                merged[valid, col : col + 2] = refinement[valid, col : col + 2]
                refined_frames.update(int(v) for v in np.where(valid)[0].tolist())
        state = self._normalize_iterative_refinement_state(bundle.get("iterative_refinement_state") or {})
        stage = str(state.get("pending_stage") or state.get("selection_stage") or "detector").strip().lower()
        if stage not in {"detector", "keypoint"}:
            stage = "detector"
        completed = int(
            state.get(
                "pending_round",
                int(state.get(f"completed_{stage}_rounds", 0) or 0) + 1,
            )
        )
        output_path = os.path.join(
            bundle["video_dir"],
            f"{bundle['artifact_prefix']}_iterative_merged_{stage}_round{completed}_anchors.npy",
        )
        atomic_save_array(output_path, merged)
        sampled = sorted(
            set(int(v) for v in bundle.get("base_sampled_frame_indices", []))
            | set(int(v) for v in bundle.get("sampled_frame_indices", []))
            | refined_frames
        )
        next_state = self._advance_iterative_refinement_state(state, stage, completed)
        next_state["selected_frame_history"] = sorted(
            set(int(v) for v in next_state.get("selected_frame_history", [])) | refined_frames
        )
        phase = dict(bundle)
        phase.pop("review_stage", None)
        phase.pop("reviewed_anchor_path", None)
        phase["anchor_coords_path"] = output_path
        phase["anchor_coords"] = merged
        phase["sampled_frame_indices"] = sampled
        phase["iterative_refinement_state"] = next_state
        if bundle.get("base_object_boxes_path"):
            phase["object_boxes_path"] = bundle.get("base_object_boxes_path")
        if bundle.get("base_object_masks_path"):
            phase["object_masks_path"] = bundle.get("base_object_masks_path")
        phase.pop("review_bundle_path", None)
        return phase, int(next_state.get("completed_rounds", completed))

    def _finalize_after_iterative_refinement(self, prepared_data: dict, output_path=None) -> dict:
        phase = dict(prepared_data)
        phase["behaveagent_detector_only"] = False
        state = dict(phase.get("iterative_refinement_state") or {})
        state["enabled"] = False
        phase["iterative_refinement_state"] = state
        prepared = self._track_refinement_phase(phase)
        if prepared.get("error"):
            return prepared
        return self.finalize_prepared_tracking(prepared, output_path=output_path)

    def continue_or_request_iterative_refinement(self, prepared_data: dict, output_path=None) -> dict | None:
        state = self._normalize_iterative_refinement_state(
            prepared_data.get("iterative_refinement_state") or {}
        )
        if not bool(state.get("enabled", False)):
            return None
        max_rounds = max(0, min(3, int(state.get("max_rounds", 0) or 0)))
        stage = self._active_iterative_refinement_stage(state)
        if max_rounds <= 0 or stage == "complete":
            return self._finalize_after_iterative_refinement(prepared_data, output_path=output_path)

        frames_per_round = max(1, int(state.get("frames_per_round", 20) or 20))
        round_index = int(state.get(f"completed_{stage}_rounds", 0) or 0) + 1
        state["selection_stage"] = stage
        emit_tracking_progress(
            "refinement",
            refinement_stage=stage,
            video=os.path.basename(prepared_data.get("video_path", "video")),
            round=int(round_index),
            rounds=int(max_rounds),
            frames_per_round=int(frames_per_round),
            skippable=False,
        )
        prepared_for_selection = dict(prepared_data)
        prepared_for_selection["iterative_refinement_state"] = state
        frame_indices = self._select_iterative_refinement_frames(prepared_for_selection, frames_per_round)
        if not frame_indices:
            tracking_diagnostic(
                f"[iterative refinement] no {stage} hard frames selected; advancing refinement stage"
            )
            return self._continue_after_empty_iterative_refinement_stage(
                prepared_for_selection,
                state,
                stage,
                round_index,
                output_path=output_path,
            )

        debug_info = self._write_iterative_refinement_debug_report(
            prepared_for_selection,
            frame_indices,
            round_index,
        )
        refine_anchor_path = self._ground_iterative_refinement_anchors(
            prepared_for_selection,
            frame_indices,
            round_index,
        )
        if not refine_anchor_path:
            tracking_diagnostic(
                f"[iterative refinement] grounding produced no {stage} refinement anchors; advancing refinement stage"
            )
            return self._continue_after_empty_iterative_refinement_stage(
                prepared_for_selection,
                state,
                stage,
                round_index,
                output_path=output_path,
            )

        next_state = dict(state)
        next_state["pending_round"] = round_index
        next_state["pending_stage"] = stage
        next_state["selection_stage"] = stage
        if debug_info:
            next_state["last_debug_report"] = debug_info
        next_state["selected_frame_history"] = sorted(
            set(int(v) for v in next_state.get("selected_frame_history", []))
            | set(int(v) for v in frame_indices)
        )
        if bool(next_state.get("review", True)):
            return self._iterative_refinement_request(
                prepared_for_selection,
                refine_anchor_path,
                frame_indices,
                next_state,
            )

        bundle_request = self._iterative_refinement_request(
            prepared_for_selection,
            refine_anchor_path,
            frame_indices,
            next_state,
        )
        bundle_path = bundle_request["entries"][0]["review_bundle_path"]
        return self._continue_behaveagent_iterative_refinement_bundle(
            bundle_path,
            reviewed_anchor_path=refine_anchor_path,
            output_path=output_path,
        )

    def _continue_behaveagent_iterative_refinement_bundle(
        self,
        bundle_path: str,
        reviewed_anchor_path: str | None = None,
        output_path=None,
    ) -> dict:
        bundle = self._load_anchor_review_bundle(bundle_path)
        phase, completed = self._merge_iterative_refinement_anchors(bundle, reviewed_anchor_path)
        state = dict(phase.get("iterative_refinement_state") or {})
        phase["behaveagent_detector_only"] = self._iterative_refinement_detector_only_for_state(state)
        emit_tracking_progress(
            "refinement",
            refinement_stage=state.get("selection_stage", "complete"),
            video=os.path.basename(phase.get("video_path", "video")),
            round=int(completed),
            rounds=int(state.get("max_rounds", 0) or 0),
            skippable=False,
        )
        tracking_diagnostic(
            f"[iterative refinement] merged reviewed stage; "
            f"{'running detector-only pass' if phase['behaveagent_detector_only'] else 'running full keypoint/final pass'}"
        )
        prepared = self._track_refinement_phase(phase)
        if prepared.get("error"):
            return prepared
        if bool((prepared.get("iterative_refinement_state") or {}).get("enabled", False)):
            return self.continue_or_request_iterative_refinement(prepared, output_path=output_path)
        return self.finalize_prepared_tracking(prepared, output_path=output_path)
