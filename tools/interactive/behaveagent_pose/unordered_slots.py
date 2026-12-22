"""Associate interchangeable keypoints consistently across frames and anchors."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from tools.interactive.behaveagent_pose.core import _compatible_pair
from tools.interactive.behaveagent_pose.slot_motion import fit_axis, multi_path, pair_path
from tools.interactive.tracking_model_library import restore_model_groups


def _unverified_legacy_pair(section: dict, item: dict) -> bool:
    labels = item.get("labels")
    return (
        section.get("reason") == "geometry_discovery"
        and isinstance(labels, (list, tuple))
        and len(labels) == 2
        and not _compatible_pair(*labels, saved=True)
    )


def _local_indices(item: dict) -> tuple[int, ...]:
    try:
        values = item.get("local_indices", [])
        return tuple(int(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        return ()


def saved_unordered_groups(diagnostics: dict, count: int) -> tuple[list[list[int]], dict]:
    """Validate saved channel sets before linking, without assigning their order."""
    groups_diag = diagnostics.get("unordered_keypoint_groups") or {}
    groups_active = groups_diag.get("active") if isinstance(groups_diag, dict) else []
    if not isinstance(groups_active, (list, tuple)):
        groups_active = []
    unordered_groups: list[list[int]] = []
    rejected = []
    accepted = []
    for item in groups_active:
        if not isinstance(item, dict):
            continue
        idxs = _local_indices(item)
        if _unverified_legacy_pair(groups_diag, item):
            rejected.append({**item, "reason": "legacy_unverified_types"})
            continue
        if (
            len(idxs) < 2
            or min(idxs) < 0
            or len(set(idxs)) != len(idxs)
            or (count > 0 and max(idxs) >= count)
        ):
            rejected.append({**item, "reason": "invalid_indices"})
            continue
        if any(set(idxs).intersection(group) for group in unordered_groups):
            rejected.append({**item, "reason": "overlap"})
            continue
        accepted.append(dict(item))
        unordered_groups.append(list(idxs))
    report = dict(groups_diag) if isinstance(groups_diag, dict) else {}
    report.update(
        enabled=bool(accepted), active=accepted, active_count=len(accepted), ignored_saved_groups=rejected
    )
    return unordered_groups, report


def saved_landmark_warning(model_card: dict) -> str:
    """Report the training risk even when a preview is unavailable or looks plausible."""
    affected = []
    for group in restore_model_groups(model_card.get("groups") or []):
        diagnostics = group.get("diagnostics")
        if not isinstance(diagnostics, dict):
            continue
        section = diagnostics.get("unordered_keypoint_groups")
        if not isinstance(section, dict):
            continue
        for item in section.get("active") or []:
            if isinstance(item, dict) and _unverified_legacy_pair(section, item):
                affected.append(" and ".join(" ".join(str(name).split()) for name in item["labels"]))
    if not affected:
        return ""
    pairs = ", ".join(dict.fromkeys(affected))
    return (
        f"The saved model treated these labels as interchangeable during training ({pairs}). "
        "BehaveAgent has disabled the unverified pairings, but the weights can still confuse these landmarks. "
        "Train a fresh model with confirmed landmark groups before using these positions."
    )


class UnorderedSlotMixin:
    @staticmethod
    def _finite_pair_distance(points: np.ndarray) -> float | None:
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 2:
            return None
        valid = ~np.isnan(pts).any(axis=1)
        if int(np.sum(valid)) < 2:
            return None
        pts = pts[valid]
        best: float | None = None
        for i in range(pts.shape[0] - 1):
            for j in range(i + 1, pts.shape[0]):
                dist = float(np.linalg.norm(pts[i] - pts[j]))
                if np.isfinite(dist):
                    best = dist if best is None else min(best, dist)
        return best

    def _unordered_track_stability_report(
        self,
        coords: np.ndarray,
        confidence: np.ndarray,
        label_order: list[str],
        groups: list[list[int]],
    ) -> dict:
        report = {
            "enabled": bool(getattr(self, "_unordered_keypoint_groups", [])),
            "note": (
                "Swap-like frames are geometric continuity warnings: the next frame "
                "would be closer to the previous frame if unordered slots were exchanged."
            ),
            "groups": [],
        }
        if not getattr(self, "_unordered_keypoint_groups", []) or coords.ndim != 3:
            return report
        for instance_idx, instance_group in enumerate(groups):
            for local_group_idx, local_group in enumerate(
                getattr(self, "_unordered_keypoint_groups", []) or []
            ):
                global_idxs = [
                    int(instance_group[int(local_idx)])
                    for local_idx in local_group
                    if 0 <= int(local_idx) < len(instance_group)
                ]
                if len(global_idxs) != 2:
                    continue
                pts = coords[:, global_idxs, :].astype(np.float32)
                conf = (
                    confidence[:, global_idxs].astype(np.float32)
                    if confidence.ndim == 2
                    else np.zeros((pts.shape[0], 2), dtype=np.float32)
                )
                both_valid = ~np.isnan(pts).any(axis=(1, 2))
                swap_frames: list[dict] = []
                direct_steps: list[float] = []
                swap_deltas: list[float] = []
                pair_dists: list[float] = []
                for frame_idx in range(1, pts.shape[0]):
                    if not both_valid[frame_idx] or not both_valid[frame_idx - 1]:
                        continue
                    prev = pts[frame_idx - 1]
                    cur = pts[frame_idx]
                    direct = float(np.linalg.norm(cur[0] - prev[0]) + np.linalg.norm(cur[1] - prev[1]))
                    swapped = float(np.linalg.norm(cur[1] - prev[0]) + np.linalg.norm(cur[0] - prev[1]))
                    pair_dist = float(np.linalg.norm(cur[0] - cur[1]))
                    direct_steps.append(direct)
                    swap_deltas.append(direct - swapped)
                    pair_dists.append(pair_dist)
                    if swapped + float(getattr(self, "debug_unordered_assignment_margin_px", 8.0)) < direct:
                        if len(swap_frames) < 80:
                            swap_frames.append(
                                {
                                    "frame": int(frame_idx),
                                    "direct_cost_px": direct,
                                    "swapped_cost_px": swapped,
                                    "advantage_px": float(direct - swapped),
                                    "pair_distance_px": pair_dist,
                                    "confidence": [float(conf[frame_idx, 0]), float(conf[frame_idx, 1])],
                                }
                            )
                item = {
                    "instance_index": int(instance_idx),
                    "local_group_index": int(local_group_idx),
                    "labels": [str(label_order[idx]) for idx in global_idxs],
                    "valid_frames": int(np.sum(both_valid)),
                    "swap_like_count": int(len(swap_frames)),
                    "swap_like_sample": swap_frames,
                    "direct_step_p95_px": float(np.percentile(np.asarray(direct_steps, dtype=np.float32), 95))
                    if direct_steps
                    else 0.0,
                    "swap_advantage_p95_px": float(
                        np.percentile(np.asarray(swap_deltas, dtype=np.float32), 95)
                    )
                    if swap_deltas
                    else 0.0,
                    "pair_distance_p05_px": float(np.percentile(np.asarray(pair_dists, dtype=np.float32), 5))
                    if pair_dists
                    else 0.0,
                    "pair_distance_p50_px": float(np.percentile(np.asarray(pair_dists, dtype=np.float32), 50))
                    if pair_dists
                    else 0.0,
                }
                report["groups"].append(item)
        return report

    def _permute_detection_to_slots(
        self,
        det: dict,
        last_slot_pos: np.ndarray,
        frame_idx: int = -1,
        object_local_side_template: np.ndarray | None = None,
    ) -> dict:
        """Reorder unordered keypoints so slot k follows the same physical point.

        Semantic pose channels are fixed by default and bypass this method.
        The geometric matching path is kept for explicitly unordered keypoint
        sets only.

        last_slot_pos: [K, 2] last-seen position per slot (NaN if uninitialised).
        """
        if getattr(self, "keypoint_order_fixed", True):
            return self._permute_unordered_detection_groups_to_slots(
                det,
                last_slot_pos,
                frame_idx=frame_idx,
                object_local_side_template=object_local_side_template,
            )

        det_kp = det.get("keypoints")
        if det_kp is None or det_kp.size == 0:
            return det
        k = det_kp.shape[0]
        if k != last_slot_pos.shape[0]:
            return det

        det_valid = ~np.isnan(det_kp).any(axis=1)
        slot_valid = ~np.isnan(last_slot_pos).any(axis=1)
        if not slot_valid.any() or not det_valid.any():
            return det

        det_idx = np.where(det_valid)[0]
        slot_idx = np.where(slot_valid)[0]
        diff = det_kp[det_idx][:, None, :] - last_slot_pos[slot_idx][None, :, :]
        cost = np.linalg.norm(diff, axis=-1)
        rows, cols = zip(*self._linear_assignment(cost)) if cost.size else ((), ())

        perm = np.full(k, -1, dtype=np.int64)
        used_dets: set[int] = set()
        for r, c in zip(rows, cols):
            d_pos = int(det_idx[int(r)])
            s_pos = int(slot_idx[int(c)])
            perm[s_pos] = d_pos
            used_dets.add(d_pos)

        unmatched_slots = [s for s in range(k) if perm[s] == -1]
        spare_dets = [d for d in range(k) if d not in used_dets]
        for s, d in zip(unmatched_slots, spare_dets):
            perm[s] = d

        det_conf = det.get("confidence")
        new_kp = np.full_like(det_kp, np.nan)
        new_conf = np.zeros_like(det_conf) if det_conf is not None else np.zeros(k, dtype=np.float32)
        for s in range(k):
            d = int(perm[s])
            if d < 0:
                continue
            new_kp[s] = det_kp[d]
            if det_conf is not None:
                new_conf[s] = det_conf[d]
        out = dict(det)
        out["keypoints"] = new_kp
        if det_conf is not None:
            out["confidence"] = new_conf
        return out

    @staticmethod
    def _peak_order(points: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Rank by confidence, using position only to break exact score ties.

        Repairs can have identical scores. The winning location must not
        depend on the order of anonymous channels or pooled candidates.
        """
        return np.lexsort((points[..., 1], points[..., 0], -scores), axis=-1)

    @classmethod
    def _distinct_peak_indices(cls, points: np.ndarray, scores: np.ndarray, radius: float) -> list[int]:
        """Only a retained, higher-ranked point may suppress another detection."""
        kept: list[int] = []
        for index in cls._peak_order(points, scores):
            if all(np.linalg.norm(points[index] - points[other]) >= radius for other in kept):
                kept.append(int(index))
        return kept

    def _dedupe_unordered_candidates(
        self, candidates: np.ndarray, min_dist_px: float | None = None
    ) -> np.ndarray:
        if candidates.size == 0:
            return candidates.reshape(-1, 3).astype(np.float32)
        arr = np.asarray(candidates, dtype=np.float32).reshape(-1, 3)
        valid = np.isfinite(arr).all(axis=1) & (arr[:, 2] > 0)
        arr = arr[valid]
        if arr.size == 0:
            return arr.reshape(-1, 3).astype(np.float32)
        min_dist = (
            max(0.0, float(getattr(self, "unordered_candidate_nms_px", 8.0)))
            if min_dist_px is None
            else max(0.0, float(min_dist_px))
        )
        kept = self._distinct_peak_indices(arr[:, :2], arr[:, 2], max(1e-6, min_dist))
        return arr[kept]

    def _coincident_slots(self, poses, scores, local, radius):
        """Return frame and local channel indices to remove, including overlapping collisions."""
        if len(local) == 2:
            a, b = local
            distance = np.linalg.norm(poses[:, a] - poses[:, b], axis=1)
            rows = np.flatnonzero(distance < radius)
            pair = np.ix_(rows, local)
            order = self._peak_order(poses[pair], scores[pair])
            return rows, np.asarray(local)[order[:, 1]]

        collision = np.zeros(len(poses), dtype=bool)
        for a, b in combinations(local, 2):
            collision |= np.linalg.norm(poses[:, a] - poses[:, b], axis=1) < radius
        rows, slots = [], []
        for frame in np.flatnonzero(collision):
            visible = np.asarray(local)[np.isfinite(poses[frame, local]).all(axis=1)]
            kept = self._distinct_peak_indices(poses[frame, visible], scores[frame, visible], radius)
            for index, slot in enumerate(visible):
                if index not in kept:
                    rows.append(frame)
                    slots.append(slot)
        return np.asarray(rows, dtype=int), np.asarray(slots, dtype=int)

    @staticmethod
    def _assignment_margin(cost: np.ndarray) -> float | None:
        """Gap between the best two associations for a pair, including partial observations."""
        rows, cols = cost.shape
        if not cost.size or cost.size == 1:
            return None
        if min(rows, cols) == 1:
            options = cost.ravel()
        elif cols == 2:
            if rows == 2:
                return abs(float(cost[0, 0] + cost[1, 1] - cost[0, 1] - cost[1, 0]))
            # Only the two best rows per column can participate in the best
            # match. Include a third in case the runner-up needs a spare row.
            indices = np.unique(np.argpartition(cost, 2, axis=0)[:3])
            totals = cost[indices, 0, None] + cost[indices, 1]
            options = totals[~np.eye(len(indices), dtype=bool)]
        else:
            return None
        best = np.partition(options, 1)
        return float(best[1] - best[0])

    def _permute_unordered_detection_groups_to_slots(
        self,
        det: dict,
        last_slot_pos: np.ndarray,
        frame_idx: int = -1,
        object_local_side_template: np.ndarray | None = None,
    ) -> dict:
        groups = getattr(self, "_unordered_keypoint_groups", []) or []
        if not groups or det.get("keypoints") is None:
            return det
        points = np.asarray(det["keypoints"], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape != last_slot_pos.shape:
            return det
        scores = det.get("confidence")
        scores = (
            np.ones(len(points), dtype=np.float32) if scores is None else np.asarray(scores, dtype=np.float32)
        )
        if scores.shape != (len(points),):
            return det
        peaks = det.get("keypoint_candidates")
        out = dict(det)
        assigned = points.copy()
        confidence = scores.copy()
        uncertain = []
        for group_index, group in enumerate(groups):
            idxs = [int(k) for k in group if 0 <= k < len(points)]
            if len(idxs) < 2:
                continue
            raw = np.column_stack((points[idxs], scores[idxs]))
            rows = []
            counts = []
            for position, idx in enumerate(idxs):
                peaks_i = peaks[idx] if peaks is not None and idx < len(peaks) else None
                values = np.asarray(peaks_i if peaks_i is not None else [], dtype=np.float32).reshape(-1, 3)
                counts.append(len(values))
                # A sparse candidate list must not erase an independent
                # measurement from a channel with no secondary peaks.
                rows.append(values if len(values) else raw[position : position + 1])
            use_pool = any(counts)
            pool = np.concatenate(rows) if use_pool else raw
            radius = (
                self._unordered_duplicate_distance_px(idxs)
                if use_pool
                else self._coincident_peak_radius(idxs)
            )
            candidates = self._dedupe_unordered_candidates(pool, radius)
            if use_pool and not len(candidates):
                candidates = self._dedupe_unordered_candidates(raw, self._coincident_peak_radius(idxs))
            stats = getattr(self, "_unordered_assignment_stats", None)
            if use_pool and len(candidates) < len(pool) and isinstance(stats, dict):
                stats["candidate_pool_pruned"] = stats.get("candidate_pool_pruned", 0) + 1

            # A measurement must be consumed exactly once. In particular, a
            # lone peak changing slots must leave its old slot unobserved.
            assigned[idxs] = np.nan
            confidence[idxs] = 0
            if not len(candidates):
                continue
            previous = last_slot_pos[idxs]
            known = np.flatnonzero(np.isfinite(previous).all(axis=1))
            if not len(known) and not use_pool and len(candidates) == len(idxs):
                assigned[idxs], confidence[idxs] = points[idxs], scores[idxs]
                continue

            xy, conf = candidates[:, :2], candidates[:, 2]
            cost = np.linalg.norm(xy[:, None] - previous[None, known], axis=2)
            spacing = getattr(self, "_unordered_group_spacing", {}).get(tuple(idxs), {})
            span = float(spacing.get("pair_distance_p50_px") or self._finite_pair_distance(previous) or 0.0)
            if len(xy) > len(idxs):
                cost += (1 - np.clip(conf[:, None], 0, 1)) * span
            axis = getattr(self, "_object_local_axis_by_group", {}).get(tuple(idxs))
            if axis is not None and object_local_side_template is not None and len(known):
                side = self._object_local_candidate_side_values(xy, points, axis)
                if side is not None:
                    template = object_local_side_template[np.asarray(idxs)[known]]
                    penalty = np.abs(side[:, None] - template)
                    cost += float(getattr(self, "object_local_side_weight", 0.35)) * np.nan_to_num(penalty)
                    if isinstance(stats, dict) and np.isfinite(template).any():
                        stats["object_local_side_costs_added"] = (
                            stats.get("object_local_side_costs_added", 0) + 1
                        )

            matches = self._linear_assignment(cost)
            # Confidence-sorted spare measurements may initialize an unseen
            # slot, but a suppressed or consumed observation cannot be reused.
            chosen = [(r, int(known[c])) for r, c in matches]
            used = {r for r, _ in chosen}
            unused = [r for r in range(len(xy)) if r not in used]
            free = [c for c in range(len(idxs)) if c not in known]
            chosen.extend(zip(unused, free))
            for row, slot in chosen:
                assigned[idxs[slot]] = xy[row]
                confidence[idxs[slot]] = conf[row]

            margin = self._assignment_margin(cost)
            ambiguous = margin is not None and margin <= 0.15 * span
            if ambiguous:
                # Keep the observation for the offline path. Do not teach a
                # new position or side template from an ambiguous association.
                uncertain.extend(idxs)
            if len(known):
                self._record_unordered_assignment_debug(
                    frame_idx=int(frame_idx),
                    group_index=group_index,
                    local_indices=idxs,
                    det=det,
                    last_slot_pos=last_slot_pos,
                    candidate_xy=xy,
                    candidate_conf=conf,
                    channel_candidate_counts=counts,
                    cost=cost,
                    assignments=chosen,
                    known_slots=known.tolist(),
                    assignment_margin=margin,
                    margin_threshold=0.15 * span,
                    candidate_pool_used=use_pool,
                )
            if isinstance(stats, dict):
                stats["accepted_slots"] = stats.get("accepted_slots", 0) + len(chosen)
                stats["held_slots"] = stats.get("held_slots", 0) + len(idxs) - len(chosen)
                if ambiguous:
                    stats["low_margin_groups_held"] = stats.get("low_margin_groups_held", 0) + 1
            if use_pool:
                self._unordered_candidate_assignment_count = getattr(
                    self, "_unordered_candidate_assignment_count", 0
                ) + len(chosen)
        out["keypoints"] = assigned
        if det.get("confidence") is not None:
            out["confidence"] = confidence
        if uncertain:
            out["ambiguous_slot_indices"] = uncertain
        if peaks is not None:
            # Motion recovery can still use fixed landmark peaks. The shared
            # unordered pool has already been assigned jointly.
            consumed = {idx for group in groups for idx in group}
            out["keypoint_candidates"] = [
                np.empty((0, 3), dtype=np.float32) if i in consumed else p for i, p in enumerate(peaks)
            ]
        return out

    def _overwrite_pairs_with_unordered_groups(
        self,
        track_pose: np.ndarray,
        anchor_pose: np.ndarray,
        anchor_valid: np.ndarray,
    ) -> list[tuple[int, int]]:
        k = min(track_pose.shape[0], anchor_pose.shape[0], anchor_valid.shape[0])
        unordered = {
            int(idx)
            for group in getattr(self, "_unordered_keypoint_groups", [])
            for idx in group
            if 0 <= int(idx) < k
        }
        pairs: list[tuple[int, int]] = []
        for idx in range(k):
            if idx not in unordered and bool(anchor_valid[idx]):
                pairs.append((idx, idx))
        for group in getattr(self, "_unordered_keypoint_groups", []) or []:
            idxs = [int(idx) for idx in group if 0 <= int(idx) < k]
            if len(idxs) < 2:
                continue
            av = np.asarray([bool(anchor_valid[idx]) for idx in idxs], dtype=bool)
            tv = ~np.isnan(track_pose[idxs]).any(axis=1)
            if av.any() and tv.any():
                a_pos = np.where(av)[0]
                t_pos = np.where(tv)[0]
                cost = np.linalg.norm(
                    anchor_pose[[idxs[p] for p in a_pos]][:, None, :]
                    - track_pose[[idxs[p] for p in t_pos]][None, :, :],
                    axis=-1,
                )
                used_a: set[int] = set()
                used_t: set[int] = set()
                for row, col in self._linear_assignment(cost):
                    local_anchor = int(a_pos[int(row)])
                    local_track = int(t_pos[int(col)])
                    pairs.append((idxs[local_track], idxs[local_anchor]))
                    used_a.add(local_anchor)
                    used_t.add(local_track)
                spare_tracks = [p for p in range(len(idxs)) if p not in used_t]
                spare_anchors = [
                    p for p in range(len(idxs)) if p not in used_a and bool(anchor_valid[idxs[p]])
                ]
                for local_track, local_anchor in zip(spare_tracks, spare_anchors):
                    pairs.append((idxs[local_track], idxs[local_anchor]))
            else:
                for idx in idxs:
                    if bool(anchor_valid[idx]):
                        pairs.append((idx, idx))
        return pairs

    def _update_object_local_side_template(
        self,
        template: np.ndarray,
        keypoints: np.ndarray,
    ) -> None:
        if not bool(getattr(self, "object_local_side_enabled", True)):
            return
        if template.ndim != 1:
            return
        pts = np.asarray(keypoints, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2:
            return
        for group in getattr(self, "_unordered_keypoint_groups", []) or []:
            idxs = [
                int(idx) for idx in group if 0 <= int(idx) < pts.shape[0] and int(idx) < template.shape[0]
            ]
            if len(idxs) < 2:
                continue
            if np.isnan(pts[idxs]).any():
                continue
            if self._finite_pair_distance(pts[idxs]) is not None and float(
                self._finite_pair_distance(pts[idxs]) or 0.0
            ) < self._unordered_duplicate_distance_px(idxs):
                continue
            axis_info = getattr(self, "_object_local_axis_by_group", {}).get(tuple(idxs))
            if axis_info is None:
                continue
            side_values = self._object_local_side_values(pts, axis_info, idxs)
            if side_values is None or side_values.shape[0] != len(idxs):
                continue
            scale = max(1e-6, float(axis_info.get("side_scale_px", 1.0)))
            for pos, local_idx in enumerate(idxs):
                val = float(side_values[pos])
                if not np.isfinite(val) or abs(val) < scale * 0.20:
                    continue
                if not np.isfinite(template[local_idx]):
                    template[local_idx] = np.float32(val)
                    stats = getattr(self, "_unordered_assignment_stats", None)
                    if isinstance(stats, dict):
                        stats["object_local_side_templates_initialized"] = (
                            int(stats.get("object_local_side_templates_initialized", 0)) + 1
                        )
                    continue
                if float(template[local_idx]) * val > 0:
                    template[local_idx] = np.float32(0.98 * float(template[local_idx]) + 0.02 * val)

    def _load_unordered_state_from_diagnostics(self, diagnostics: dict) -> dict:
        """Restore unordered-keypoint geometry saved with a trained model.

        Model-library inference does not have the original training labels in
        memory, so it must recover the unordered groups and object-local axes
        from the training summary before linking/canonicalizing slots.
        """
        diagnostics = dict(diagnostics or {})

        try:
            count = int(diagnostics.get("keypoints_per_object") or 0)
        except (TypeError, ValueError):
            count = 0
        unordered_groups, report = saved_unordered_groups(diagnostics, count)
        self._unordered_keypoint_groups = unordered_groups
        self._unordered_keypoint_group_diag = report
        active_keys = {tuple(g) for g in unordered_groups}

        spacing_diag = diagnostics.get("unordered_group_spacing")
        if not isinstance(spacing_diag, dict):
            spacing_diag = {}
        self._unordered_group_spacing = {}
        for item in spacing_diag.get("active") or []:
            if not isinstance(item, dict):
                continue
            idxs = _local_indices(item)
            if idxs not in active_keys:
                continue
            restored = dict(item)
            try:
                p05 = float(item.get("pair_distance_p05_px") or 0)
                median = float(item.get("pair_distance_p50_px") or 0)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(median) or median <= 0:
                continue
            restored["pair_distance_p50_px"] = median
            if np.isfinite(p05) and p05 > 0:
                threshold = self._spacing_threshold(p05, median)
            else:
                # A median cannot establish the lower tail of the distribution.
                # Older cards may include a measured threshold or none at all.
                try:
                    saved = float(item.get("duplicate_distance_px") or 0)
                except (TypeError, ValueError):
                    saved = 0
                threshold = min(max(0.0, saved), self._spacing_threshold(median, median))
            restored["duplicate_distance_px"] = threshold
            self._unordered_group_spacing[idxs] = restored
        self._unordered_group_spacing_diag = {
            **(spacing_diag or {}),
            "enabled": bool(self._unordered_group_spacing),
            "active": list(self._unordered_group_spacing.values()),
            "active_count": len(self._unordered_group_spacing),
            "duplicate_floor_px": float(getattr(self, "unordered_duplicate_distance_floor_px", 0.0)),
        }

        axis_diag = diagnostics.get("object_local_axis")
        self._object_local_axis_by_group = {}
        axis_ref: dict[tuple[int, ...], tuple[int, int]] = {}
        if isinstance(axis_diag, dict):
            for item in axis_diag.get("active") or []:
                if not isinstance(item, dict):
                    continue
                idxs = _local_indices(item)
                if idxs not in active_keys:
                    continue
                try:
                    center = int(item["center_index"])
                    reference = int(item["reference_index"])
                    length = float(item.get("axis_length_p50_px") or 0)
                    scale = float(item.get("side_scale_px") or 0)
                    quality = float(item.get("axis_quality", 1))
                except (KeyError, TypeError, ValueError):
                    continue
                if (
                    center == reference
                    or min(center, reference) < 0
                    or (count > 0 and max(center, reference) >= count)
                    or any(center in group or reference in group for group in active_keys)
                    or not np.isfinite([length, scale, quality]).all()
                ):
                    continue
                self._object_local_axis_by_group[idxs] = {
                    **item,
                    "center_index": center,
                    "reference_index": reference,
                    "axis_length_p50_px": length,
                    "side_scale_px": max(1e-6, scale),
                    "axis_quality": min(max(quality, 0), 1),
                }
                axis_ref[idxs] = (center, reference)
        self._object_local_axis_diag = {
            **(axis_diag if isinstance(axis_diag, dict) else {}),
            "enabled": bool(self._object_local_axis_by_group),
            "active": list(self._object_local_axis_by_group.values()),
            "active_count": len(self._object_local_axis_by_group),
        }
        saved_axis_ref = diagnostics.get("unordered_group_axis_ref")
        if isinstance(saved_axis_ref, dict):
            for key, value in saved_axis_ref.items():
                try:
                    idxs = tuple(int(v) for v in str(key).replace(",", " ").split())
                    ref = tuple(int(v) for v in value)
                    if idxs in active_keys and idxs not in axis_ref and len(ref) == 2:
                        axis_ref[idxs] = (int(ref[0]), int(ref[1]))
                except Exception:
                    continue
        self._unordered_group_axis_ref = axis_ref

        return {
            "enabled": bool(unordered_groups),
            "groups": [{"local_indices": list(group)} for group in unordered_groups],
            "group_count": int(len(unordered_groups)),
            "ignored_saved_groups": report["ignored_saved_groups"],
            "spacing_count": int(len(self._unordered_group_spacing)),
            "object_axis_count": int(len(self._object_local_axis_by_group)),
        }

    def _canonicalize_unordered_slots(
        self,
        dense_coords: np.ndarray,
        confidence: np.ndarray | None,
        groups: list[list[int]],
        *,
        flags: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict]:
        """Keep anonymous coordinates, scores and repair provenance in temporal order."""
        local_groups = getattr(self, "_unordered_keypoint_groups", []) or []
        diag = {
            "enabled": bool(local_groups),
            "group_count": 0,
            "swapped_frames": 0,
            "ambiguous_frames": 0,
            "skipped_frames": 0,
            "groups": [],
            "default_output": bool(local_groups),
        }
        if dense_coords is None or not local_groups or not groups or np is None:
            if not local_groups:
                diag["reason"] = "no_unordered_groups"
            return dense_coords, confidence, diag

        arr = np.asarray(dense_coords, dtype=np.float32)
        was_2d = arr.ndim == 2
        if was_2d:
            if arr.shape[1] % 2 != 0:
                diag["enabled"] = False
                diag["reason"] = "coordinate_shape_mismatch"
                return dense_coords, confidence, diag
            out = arr.reshape(arr.shape[0], arr.shape[1] // 2, 2).copy()
        elif arr.ndim == 3 and arr.shape[2] == 2:
            out = arr.copy()
        else:
            diag["enabled"] = False
            diag["reason"] = "coordinate_shape_mismatch"
            return dense_coords, confidence, diag

        conf = None if confidence is None else np.asarray(confidence, dtype=np.float32).copy()
        if conf is not None and (conf.ndim != 2 or conf.shape[:2] != out.shape[:2]):
            conf = None

        movable = {k for members in local_groups for k in members}
        max_gap = int(getattr(self, "keypoint_motion_gate_reset_gap", 30))
        axes = getattr(self, "_object_local_axis_by_group", {})
        diag["duplicates_removed"] = 0
        for instance_idx, instance in enumerate(groups):
            if not instance or min(instance) < 0 or max(instance) >= out.shape[1]:
                continue
            fixed = [i for i in range(len(instance)) if i not in movable]
            poses = out[:, instance].copy()
            scores = np.ones(poses.shape[:2], dtype=np.float32)
            if conf is not None:
                scores = np.clip(np.nan_to_num(conf[:, instance]), 0, 1)
                poses[scores <= 0] = np.nan
            # Repairs remain in the output, but cannot be used as observations
            # to infer another point's motion, orientation or identity.
            repaired = flags[:, instance] != 0 if flags is not None else None
            measured = poses
            if repaired is not None:
                scores[repaired] = 0
                measured = poses.copy()
                measured[repaired] = np.nan
            scores[~np.isfinite(poses).all(axis=-1)] = 0
            for local_group_idx, members in enumerate(local_groups):
                local = tuple(members)
                if len(local) < 2 or min(local) < 0 or max(local) >= len(instance):
                    continue
                channels = [instance[k] for k in local]
                spacing = getattr(self, "_unordered_group_spacing", {}).get(local, {})
                span = float(spacing.get("pair_distance_p50_px") or 0.0)
                radius = max(1e-6, self._coincident_peak_radius(local))
                rows, dropped = self._coincident_slots(poses, scores, local, radius)
                duplicates = len(rows)
                if duplicates:
                    columns = np.asarray(instance)[dropped]
                    poses[rows, dropped] = np.nan
                    measured[rows, dropped] = np.nan
                    scores[rows, dropped] = 0
                    out[rows, columns] = np.nan
                    if conf is not None:
                        conf[rows, columns] = 0
                    if flags is not None:
                        flags[rows, columns] = 0
                complete = np.isfinite(measured[:, local]).all(axis=(1, 2))
                skipped = int((~complete).sum())
                ambiguous = 0
                axis = None
                if len(local) == 2:
                    weight = float(getattr(self, "object_local_side_weight", 0.35))
                    minimum = float(getattr(self, "object_local_side_min_axis_px", 0.0))
                    if weight > 0 and getattr(self, "object_local_side_enabled", True):
                        axis = axes.get(local)
                        if axis and any(
                            axis.get(k) not in fixed for k in ("center_index", "reference_index")
                        ):
                            axis = None
                        # Old bundles may have no learned axis, or an axis
                        # involving another unordered channel. Infer only from
                        # confident predictions in this instance in that case.
                        if axis is None and len(fixed) >= 2:
                            support = measured.copy()
                            support[scores < 0.25] = np.nan
                            axis = fit_axis(support, local, fixed, None, 8, minimum)
                    swapped, uncertain = pair_path(
                        measured, scores, local, span, axis, minimum, weight, max_gap, tuple(fixed)
                    )
                    ambiguous = int(uncertain.sum())
                    order = np.tile([0, 1], (len(poses), 1))
                    order[swapped] = [1, 0]
                else:
                    order = multi_path(measured[:, local], scores[:, local], max_gap, self._linear_assignment)
                    swapped = (order != np.arange(len(local))).any(axis=1)
                changed = int(swapped.sum())
                if changed:
                    source = np.asarray(channels)[order]
                    time = np.arange(len(out))[:, None]
                    out[:, channels] = out[time, source]
                    if conf is not None:
                        conf[:, channels] = conf[time, source]
                    if flags is not None:
                        flags[:, channels] = flags[time, source]
                diag["groups"].append(
                    {
                        "instance_index": instance_idx,
                        "local_group_index": local_group_idx,
                        "local_indices": list(local),
                        "global_indices": channels,
                        "axis": axis,
                        "pair_distance_p50_px": span,
                        "coincident_peak_radius_px": radius,
                        "swapped_frames": changed,
                        "ambiguous_frames": ambiguous,
                        "skipped_frames": skipped,
                        "duplicates_removed": duplicates,
                    }
                )
                diag["group_count"] += 1
                diag["swapped_frames"] += changed
                diag["ambiguous_frames"] += ambiguous
                diag["skipped_frames"] += skipped
                diag["duplicates_removed"] += duplicates

        result = out.reshape(arr.shape[0], out.shape[1] * 2) if was_2d else out
        return result.astype(np.float32, copy=False), conf, diag
