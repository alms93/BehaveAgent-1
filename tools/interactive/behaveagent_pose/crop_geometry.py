"""Estimate geometry and keypoint support from reviewed anchor observations."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from tools.interactive.behaveagent_pose.core import (
    _compatible_pair,
    _dedupe_label,
    _hungarian_match_keypoints,
    _pose_flag,
    _PoseObservation,
    _unordered_alias_base,
    _unordered_slot_suffix,
    torch,
)
from tools.interactive.behaveagent_pose.slot_motion import axis_minimum, fit_axis


def _spanning_forest(distance: np.ndarray) -> list[tuple[int, int]]:
    """Connect nearby landmarks without inventing edges between disjoint observations."""
    edges = []
    remaining = set(range(len(distance)))
    while remaining:
        tree = [min(remaining)]
        remaining.remove(tree[0])
        while remaining:
            best = min(
                ((i, j) for i in tree for j in sorted(remaining)),
                key=lambda pair: distance[pair],
            )
            if not np.isfinite(distance[best]):
                break
            edges.append(best)
            tree.append(best[1])
            remaining.remove(best[1])
    return edges


class CropGeometryMixin:
    def _compute_crop_skeleton_bones(self, dataset, num_keypoints: int) -> None:
        """Fit a median-distance forest, sharing each edge across interchangeable slots.

        Swapping labels in an anchor must leave the graph unchanged. Swapping
        matched output slots must also leave its loss unchanged. Pool distances
        before building the tree, then distribute the weight of each selected
        connection uniformly over all its equivalent edges.
        """
        self._crop_skeleton_bones = []
        self._crop_skeleton_weights = []
        k = int(num_keypoints)
        if k < 2:
            return
        groups = getattr(self, "_unordered_keypoint_groups", [])
        if not self.keypoint_order_fixed:
            groups = [range(k)]
        representative = list(range(k))
        for group in groups:
            for index in group:
                representative[index] = min(group)

        def edge_type(i, j):
            return tuple(sorted((representative[i], representative[j])))

        members = defaultdict(list)
        for pair in combinations(range(k), 2):
            members[edge_type(*pair)].append(pair)
        lengths = defaultdict(list)
        for sample in dataset.samples:
            points = np.asarray(sample["points"], dtype=np.float32)
            valid = np.asarray(sample["valid"], dtype=bool)
            if points.shape != (k, 2) or valid.shape != (k,):
                continue
            visible = np.flatnonzero(valid & np.isfinite(points).all(axis=1))
            for i, j in combinations(visible, 2):
                lengths[edge_type(i, j)].append(float(np.linalg.norm(points[i] - points[j])))

        distance = np.full((k, k), np.inf)
        for kind, values in lengths.items():
            median = float(np.median(values))
            for i, j in members[kind]:
                distance[i, j] = distance[j, i] = median
        tree = _spanning_forest(distance)
        if not groups:
            self._crop_skeleton_bones = tree
            self._crop_skeleton_weights = [1.0] * len(tree)
            return
        counts = Counter(edge_type(*edge) for edge in tree)
        for kind, count in counts.items():
            edges = members[kind]
            self._crop_skeleton_bones.extend(edges)
            self._crop_skeleton_weights.extend([count / len(edges)] * len(edges))

    def _fit_unordered_keypoint_groups(self, coords=None, groups=None, label_order=None) -> dict:
        """Use declared groups, or verify compatible label pairs against anchor geometry."""
        self._unordered_keypoint_groups = []
        self._unordered_group_axis_ref = {}
        diag = {"enabled": False, "active": [], "rejected": [], "active_count": 0}
        self._unordered_keypoint_group_diag = diag
        override = getattr(self, "unordered_groups_override", None)
        if override is not None:
            self._unordered_keypoint_groups = [list(group) for group in override]
            diag.update(
                enabled=bool(override),
                reason="explicit_override",
                active=[{"local_indices": list(group)} for group in override],
                active_count=len(override),
            )
            return diag

        auto = _pose_flag("BEHAVEAGENT_POSE_UNORDERED_AUTODISCOVER", default=True)
        if not auto or coords is None or not groups or not label_order:
            diag["reason"] = "disabled" if not auto else "missing_layout_or_anchors"
            return diag
        size = len(groups[0])
        if size < 4 or any(len(group) != size for group in groups):
            diag["reason"] = "insufficient_or_mixed_layout"
            return diag

        # Geometry can make unrelated landmarks look symmetric. Establish
        # compatible types in every instance before considering an axis.
        centers = getattr(self, "_center_keypoint_local_indices", []) or []
        center = centers[0] if centers else None
        candidates = [
            (i, j)
            for i, j in combinations(range(size), 2)
            if center not in (i, j)
            and all(_compatible_pair(label_order[g[i]], label_order[g[j]]) for g in groups)
        ]
        if not candidates:
            diag["reason"] = "no_compatible_labels"
            return diag
        poses = np.asarray(coords)[:, groups, :].reshape(-1, size, 2)
        poses = poses[np.isfinite(poses).all(axis=2).sum(axis=1) >= max(4, (size + 1) // 2)]
        min_frames = 8
        if len(poses) < min_frames:
            diag["reason"] = "insufficient_anchor_frames"
            return diag

        poses = poses.astype(np.float64)
        pivot = np.nanmean(poses, axis=1) if center is None else poses[:, center]
        offsets = poses - pivot[:, None, :]
        min_lat = float(os.environ.get("BEHAVEAGENT_POSE_UNORDERED_MIN_LATERAL_FRAC", "0.10"))
        threshold = float(os.environ.get("BEHAVEAGENT_POSE_UNORDERED_SYM_FRAC", "0.70"))

        def symmetry(i: int, j: int, reference: int) -> float:
            axis = offsets[:, reference]
            length_sq = np.sum(axis**2, axis=1)
            axis = axis / np.where(length_sq > 1e-12, length_sq, np.nan)[:, None]
            normal = np.column_stack((-axis[:, 1], axis[:, 0]))
            left = np.sum(offsets[:, i] * normal, axis=1)
            right = np.sum(offsets[:, j] * normal, axis=1)
            axial = np.sum((offsets[:, i] - offsets[:, j]) * axis, axis=1)
            usable = (np.abs(left) >= min_lat) & (np.abs(right) >= min_lat)
            if np.count_nonzero(usable) < min_frames:
                return 0.0
            mirrored = (left * right < 0) & (np.abs(left + right) < 0.35) & (np.abs(axial) < 0.30)
            return float(mirrored[usable].mean())

        ranked = []
        for i, j in candidates:
            score = max(symmetry(i, j, k) for k in range(size) if k not in (i, j, center))
            ranked.append((score, i, j))
        used: set[int] = set()
        for score, i, j in sorted(ranked, key=lambda item: -item[0]):
            item = {
                "local_indices": [i, j],
                "labels": [str(label_order[groups[0][k]]) for k in (i, j)],
                "symmetry_frac": score,
            }
            if score < threshold or used.intersection((i, j)):
                diag["rejected"].append(item)
                continue
            diag["active"].append(item)
            self._unordered_keypoint_groups.append([i, j])
            used.update((i, j))
        diag.update(
            enabled=bool(used),
            active_count=len(diag["active"]),
            reason="bilateral_geometry" if used else "no_symmetric_pairs",
        )
        return diag

    def _unordered_output_label_order(
        self,
        label_order: list[str],
        groups: list[list[int]],
    ) -> tuple[list[str], dict]:
        out = [str(label) for label in label_order]
        used = set(out)
        aliases: dict[str, str] = {}
        slot_groups: list[dict] = []

        for instance_idx, instance_group in enumerate(groups):
            for local_group in getattr(self, "_unordered_keypoint_groups", []) or []:
                global_indices: list[int] = []
                for local_idx in local_group:
                    if 0 <= int(local_idx) < len(instance_group):
                        global_idx = int(instance_group[int(local_idx)])
                        if 0 <= global_idx < len(out):
                            global_indices.append(global_idx)
                if len(global_indices) < 2:
                    continue

                original_labels = [str(label_order[idx]) for idx in global_indices]
                base = _unordered_alias_base(original_labels)
                group_aliases: list[dict] = []
                for slot_pos, global_idx in enumerate(global_indices):
                    old_label = str(label_order[global_idx])
                    used.discard(out[global_idx])
                    alias = _dedupe_label(f"{base}_{_unordered_slot_suffix(slot_pos)}", used)
                    out[global_idx] = alias
                    aliases[old_label] = alias
                    group_aliases.append(
                        {
                            "index": int(global_idx),
                            "source_label": old_label,
                            "slot_label": alias,
                        }
                    )
                slot_groups.append(
                    {
                        "instance_index": int(instance_idx),
                        "base": base,
                        "slots": group_aliases,
                    }
                )

        diag = {
            "enabled": bool(slot_groups),
            "label_order": out,
            "aliases": aliases,
            "groups": slot_groups,
            "note": (
                "Unordered keypoint groups are exported as stable slot labels. "
                "Slot labels preserve temporal identity but do not claim semantic left/right identity."
            )
            if slot_groups
            else None,
        }
        return out, diag

    def _spacing_threshold(self, p05: float, median: float) -> float:
        """Bound suppression by observed separation, even for very small landmarks."""
        floor = max(0.0, float(getattr(self, "unordered_duplicate_distance_floor_px", 0.0)))
        frac = max(0.0, float(getattr(self, "unordered_duplicate_distance_frac", 0.45)))
        lower = max(0.0, float(getattr(self, "unordered_duplicate_p05_frac", 0.85)))
        return max(floor, min(median * frac, p05 * lower))

    def _fit_unordered_group_spacing(
        self,
        coords: np.ndarray,
        groups: list[list[int]],
    ) -> dict:
        self._unordered_group_spacing = {}
        diag = {
            "enabled": bool(getattr(self, "unordered_conservative_assignment", True)),
            "active": [],
            "rejected": [],
            "duplicate_distance_frac": float(getattr(self, "unordered_duplicate_distance_frac", 0.45)),
            "duplicate_p05_frac": float(getattr(self, "unordered_duplicate_p05_frac", 0.85)),
            "duplicate_floor_px": float(getattr(self, "unordered_duplicate_distance_floor_px", 0.0)),
        }
        if not bool(getattr(self, "unordered_conservative_assignment", True)):
            diag["reason"] = "disabled"
            self._unordered_group_spacing_diag = diag
            return diag
        local_groups = getattr(self, "_unordered_keypoint_groups", []) or []
        if not local_groups:
            diag["reason"] = "no_unordered_groups"
            self._unordered_group_spacing_diag = diag
            return diag

        coords_arr = np.asarray(coords, dtype=np.float32)
        for local_group in local_groups:
            idxs = tuple(int(idx) for idx in local_group)
            if len(idxs) < 2:
                continue
            # Measure separation in the source coordinate system. Pool
            # observations across instances, never across different groups.
            distances = []
            for instance in groups:
                for i, j in combinations(idxs, 2):
                    a, b = instance[i], instance[j]
                    d = np.linalg.norm(coords_arr[:, a] - coords_arr[:, b], axis=1)
                    distances.extend(d[np.isfinite(d) & (d > 0)])
            if len(distances) < 3:
                diag["rejected"].append(
                    {
                        "local_indices": list(idxs),
                        "reason": "insufficient_distances",
                        "samples": int(len(distances)),
                    }
                )
                continue
            arr = np.asarray(distances, dtype=np.float32)
            p05 = float(np.percentile(arr, 5))
            p50 = float(np.percentile(arr, 50))
            duplicate_px = self._spacing_threshold(p05, p50)
            item = {
                "local_indices": list(idxs),
                "samples": int(arr.size),
                "pair_distance_p05_px": p05,
                "pair_distance_p50_px": p50,
                "pair_distance_p95_px": float(np.percentile(arr, 95)),
                "duplicate_distance_px": float(duplicate_px),
            }
            self._unordered_group_spacing[idxs] = item
            diag["active"].append(item)
        diag["active_count"] = int(len(self._unordered_group_spacing))
        if not self._unordered_group_spacing and "reason" not in diag:
            diag["reason"] = "no_stable_spacing"
        stats = getattr(self, "_unordered_assignment_stats", None)
        if isinstance(stats, dict) and self._unordered_group_spacing:
            vals = [
                float(item.get("duplicate_distance_px", 0.0))
                for item in self._unordered_group_spacing.values()
            ]
            vals = [v for v in vals if np.isfinite(v) and v > 0]
            if vals:
                stats["candidate_distance_threshold_px"] = float(
                    np.median(np.asarray(vals, dtype=np.float32))
                )
        self._unordered_group_spacing_diag = diag
        return diag

    def _unordered_duplicate_distance_px(self, idxs: list[int] | tuple[int, ...]) -> float:
        key = tuple(int(idx) for idx in idxs)
        stats = getattr(self, "_unordered_group_spacing", {}).get(key)
        if stats is not None:
            return float(stats.get("duplicate_distance_px", 0.0))
        # Without scale evidence only exact coincidences can be identified.
        return 0.0

    def _coincident_peak_radius(self, group: list[int] | tuple[int, ...]) -> float:
        """Use the stricter collision bound for independent landmark channels.

        Several local maxima from the same heatmap need a broader exclusion
        radius than distinct channels that approach one another in projection.
        """
        radius = self._unordered_duplicate_distance_px(group)
        bounds = getattr(self, "_duplicate_keypoint_guard_thresholds", {})
        for edge in combinations(sorted(group), 2):
            radius = min(radius, bounds.get(edge, radius))
        return radius

    def _fit_object_local_axes(
        self,
        coords: np.ndarray,
        groups: list[list[int]],
    ) -> dict:
        self._object_local_axis_by_group = {}
        self._unordered_group_axis_ref = {}
        diag = {
            "enabled": bool(getattr(self, "object_local_side_enabled", True)),
            "active": [],
            "rejected": [],
            "weight": float(getattr(self, "object_local_side_weight", 0.35)),
            "min_axis_px": float(getattr(self, "object_local_side_min_axis_px", 0.0)),
            "min_samples": int(getattr(self, "object_local_side_min_samples", 4)),
        }
        self._object_local_axis_diag = diag
        local_groups = getattr(self, "_unordered_keypoint_groups", []) or []
        if not diag["enabled"] or not local_groups or not groups:
            diag["reason"] = "disabled" if not diag["enabled"] else "no_unordered_groups"
            return diag

        centers = getattr(self, "_center_keypoint_local_indices", []) or []
        center = centers[0] if centers else None
        movable = {k for family in local_groups for k in family}
        fixed = [i for i in range(len(groups[0])) if i not in movable]
        poses = np.asarray(coords)[:, groups].reshape(-1, len(groups[0]), 2)
        for local_group in local_groups:
            key = tuple(local_group)
            axis = fit_axis(poses, key, fixed, center, diag["min_samples"], diag["min_axis_px"])
            if axis is None:
                diag["rejected"].append({"local_indices": list(key), "reason": "no_reliable_axis"})
                continue
            self._object_local_axis_by_group[key] = axis
            self._unordered_group_axis_ref[key] = (axis["center_index"], axis["reference_index"])
            diag["active"].append(axis)
        diag["active_count"] = len(diag["active"])
        return diag

    def _object_local_side_values(
        self,
        points: np.ndarray,
        axis_info: dict,
        local_indices: list[int] | tuple[int, ...],
    ) -> np.ndarray | None:
        return self._object_local_candidate_side_values(points[list(local_indices)], points, axis_info)

    def _object_local_candidate_side_values(
        self,
        candidate_xy: np.ndarray,
        axis_points: np.ndarray,
        axis_info: dict,
    ) -> np.ndarray | None:
        candidates = np.asarray(candidate_xy, dtype=np.float32).reshape(-1, 2)
        pts = np.asarray(axis_points, dtype=np.float32)
        center_idx = int(axis_info.get("center_index", -1))
        ref_idx = int(axis_info.get("reference_index", -1))
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or center_idx < 0
            or ref_idx < 0
            or center_idx >= pts.shape[0]
            or ref_idx >= pts.shape[0]
        ):
            return None
        center = pts[center_idx]
        ref = pts[ref_idx]
        if np.isnan(center).any() or np.isnan(ref).any():
            return None
        axis = ref - center
        axis_len = float(np.linalg.norm(axis))
        if axis_len < axis_minimum(axis_info, float(getattr(self, "object_local_side_min_axis_px", 0.0))):
            return None
        unit = axis / np.float32(max(axis_len, 1e-6))
        perp = np.array([-unit[1], unit[0]], dtype=np.float32)
        return ((candidates - center[None, :]) @ perp).astype(np.float32)

    def _partial_unordered_keypoint_perm(
        self,
        pred_points: "torch.Tensor",
        target_points: "torch.Tensor",
        target_valid: "torch.Tensor",
        object_valid: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        if torch is None:
            raise RuntimeError("Torch unavailable")
        squeeze_object = pred_points.dim() == 3
        if squeeze_object:
            pred = pred_points.unsqueeze(1)
            target = target_points.unsqueeze(1)
            valid = target_valid.unsqueeze(1)
            obj_valid = torch.ones(pred.shape[:2], device=pred.device, dtype=pred.dtype)
        else:
            pred = pred_points
            target = target_points
            valid = target_valid
            obj_valid = (
                torch.ones(pred.shape[:2], device=pred.device, dtype=pred.dtype)
                if object_valid is None
                else object_valid.to(device=pred.device, dtype=pred.dtype)
            )
        b, m, k = pred.shape[:3]
        perm = torch.full((b, m, k), -1, device=pred.device, dtype=torch.long)
        unordered = {
            int(idx)
            for group in getattr(self, "_unordered_keypoint_groups", [])
            for idx in group
            if 0 <= int(idx) < k
        }
        base_valid = (valid > 0.5) & (obj_valid.unsqueeze(-1) > 0.5)
        for idx in range(k):
            if idx not in unordered:
                perm[:, :, idx] = torch.where(
                    base_valid[:, :, idx],
                    torch.full((b, m), idx, device=pred.device, dtype=torch.long),
                    perm[:, :, idx],
                )
        for group in getattr(self, "_unordered_keypoint_groups", []):
            idxs = [int(idx) for idx in group if 0 <= int(idx) < k]
            if len(idxs) < 2:
                continue
            sub_perm = _hungarian_match_keypoints(
                pred[:, :, idxs, :].float(),
                target[:, :, idxs, :].float(),
                valid[:, :, idxs],
                obj_valid,
            )
            for pred_pos, abs_pred_idx in enumerate(idxs):
                match = sub_perm[:, :, pred_pos]
                abs_target = torch.full_like(match, -1)
                for target_pos, abs_target_idx in enumerate(idxs):
                    abs_target = torch.where(
                        match == int(target_pos),
                        torch.full_like(match, int(abs_target_idx)),
                        abs_target,
                    )
                perm[:, :, abs_pred_idx] = abs_target
        return perm.squeeze(1) if squeeze_object else perm

    def _fit_pose_crop_center_offset(
        self,
        observations_by_frame: dict[int, list[_PoseObservation]],
    ) -> dict:
        enabled = bool(getattr(self, "pose_crop_center_offset_enabled", True))
        max_frac = max(0.0, float(getattr(self, "pose_crop_center_offset_max_frac", 0.30)))
        max_mad_frac = max(0.0, float(getattr(self, "pose_crop_center_offset_max_mad_frac", 0.45)))
        min_samples = max(1, int(getattr(self, "pose_crop_center_offset_min_samples", 3)))
        crop_side = max(1.0, float(getattr(self, "_default_crop_side", 0.0) or 0.0))
        max_norm = crop_side * max_frac
        max_mad = crop_side * max_mad_frac
        offsets: list[np.ndarray] = []
        for frame_obs in observations_by_frame.values():
            for obs in frame_obs:
                center = np.asarray(obs.center, dtype=np.float32)
                if center.shape != (2,) or np.isnan(center).any():
                    continue
                valid = np.asarray(obs.valid, dtype=bool)
                pts = np.asarray(obs.keypoints, dtype=np.float32)
                if pts.ndim != 2 or pts.shape[1] != 2 or valid.shape[0] != pts.shape[0]:
                    continue
                pts = pts[valid & ~np.isnan(pts).any(axis=1)]
                if pts.shape[0] < 2:
                    continue
                extent_center = np.array(
                    [
                        0.5 * (float(np.min(pts[:, 0])) + float(np.max(pts[:, 0]))),
                        0.5 * (float(np.min(pts[:, 1])) + float(np.max(pts[:, 1]))),
                    ],
                    dtype=np.float32,
                )
                offset = extent_center - center
                if np.isnan(offset).any():
                    continue
                if max_norm > 0:
                    norm = float(np.linalg.norm(offset))
                    if norm > max_norm:
                        offset = offset * np.float32(max_norm / max(norm, 1e-6))
                offsets.append(offset.astype(np.float32))

        offset_mad = 0.0
        if not enabled or len(offsets) < min_samples or max_norm <= 0:
            offset = np.zeros(2, dtype=np.float32)
            reason = "disabled" if not enabled else "insufficient_samples"
            active = False
        else:
            stacked = np.stack(offsets, axis=0).astype(np.float32)
            offset = np.median(stacked, axis=0).astype(np.float32)
            offset_mad = float(np.median(np.linalg.norm(stacked - offset[None], axis=1)))
            norm = float(np.linalg.norm(offset))
            if max_mad > 0 and offset_mad > max_mad:
                offset = np.zeros(2, dtype=np.float32)
                active = False
                reason = "unstable_anchor_offsets"
            else:
                active = bool(norm >= 1.0)
                reason = "ok" if active else "near_zero_offset"

        self._pose_crop_center_offset = offset.astype(np.float32)
        diag = {
            "enabled": enabled,
            "active": active,
            "reason": reason,
            "samples": int(len(offsets)),
            "min_samples": int(min_samples),
            "offset_xy": [float(offset[0]), float(offset[1])],
            "offset_norm_px": float(np.linalg.norm(offset)),
            "offset_mad_px": float(offset_mad),
            "max_norm_px": float(max_norm),
            "max_mad_px": float(max_mad),
            "max_frac": float(max_frac),
            "max_mad_frac": float(max_mad_frac),
        }
        self._pose_crop_center_offset_diag = diag
        return diag

    def _apply_pose_crop_center_offset(
        self,
        center_xy: np.ndarray,
        frame_h: int,
        frame_w: int,
    ) -> np.ndarray:
        center = np.asarray(center_xy, dtype=np.float32)
        if center.shape != (2,) or np.isnan(center).any():
            return center.astype(np.float32, copy=True)
        offset = np.asarray(
            getattr(self, "_pose_crop_center_offset", np.zeros(2, dtype=np.float32)), dtype=np.float32
        )
        if offset.shape != (2,) or np.isnan(offset).any():
            return center.astype(np.float32, copy=True)
        out = center + offset
        out[0] = np.float32(np.clip(float(out[0]), 0.0, max(float(frame_w - 1), 0.0)))
        out[1] = np.float32(np.clip(float(out[1]), 0.0, max(float(frame_h - 1), 0.0)))
        return out.astype(np.float32)

    def _keypoint_motion_gate_px(self, frame_gap: int = 1) -> float:
        base = max(
            float(getattr(self, "keypoint_motion_gate_floor_px", 35.0)),
            self._match_gate_px() * float(getattr(self, "keypoint_motion_gate_multiplier", 2.0)),
        )
        cap_px = float(getattr(self, "keypoint_motion_gate_cap_px", 120.0))
        if cap_px > 0:
            base = min(base, cap_px)
        gap_cap = int(getattr(self, "keypoint_motion_gate_gap_cap", 3))
        gap = max(1, min(int(frame_gap), max(1, gap_cap)))
        return float(base * gap)

    def _unique_center_keypoint_index(self) -> int | None:
        indices = [int(idx) for idx in getattr(self, "_center_keypoint_local_indices", []) if idx is not None]
        if not indices:
            return None
        first = indices[0]
        if all(idx == first for idx in indices):
            return first
        return None

    def _fit_keypoint_anchor_support(
        self,
        observations_by_frame: dict[int, list[_PoseObservation]],
        num_keypoints: int,
    ) -> dict:
        counts = np.zeros(int(num_keypoints), dtype=np.int32)
        for obs_list in observations_by_frame.values():
            for obs in obs_list:
                valid = np.asarray(obs.valid, dtype=bool).reshape(-1)
                n = min(valid.shape[0], counts.shape[0])
                if n > 0:
                    counts[:n] += valid[:n].astype(np.int32)
        min_anchors = max(1, int(os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_SUPPORT_MIN_ANCHORS", "1")))
        supported = counts >= int(min_anchors)
        if counts.size and not np.any(supported):
            supported[:] = True
        self._keypoint_anchor_supported = supported.astype(bool)
        diag = {
            "min_anchors": int(min_anchors),
            "counts": [int(v) for v in counts.tolist()],
            "supported": [bool(v) for v in supported.tolist()],
            "unsupported_indices": [int(i) for i, ok in enumerate(supported.tolist()) if not bool(ok)],
        }
        self._keypoint_anchor_support_diag = diag
        return diag

    def _supported_keypoint_mask(self, size: int | None = None) -> np.ndarray:
        active = int(size if size is not None else getattr(self, "_active_num_keypoints", 0))
        mask = np.asarray(getattr(self, "_keypoint_anchor_supported", np.ones(0, dtype=bool)), dtype=bool)
        if active <= 0:
            active = int(mask.shape[0])
        if active <= 0:
            return np.ones(0, dtype=bool)
        if mask.shape[0] < active:
            out = np.ones(active, dtype=bool)
            out[: mask.shape[0]] = mask
            return out
        return mask[:active].copy()
