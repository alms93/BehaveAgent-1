"""Assign observations to tracks and repair trajectories across gaps."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from tools.interactive.behaveagent_pose.assignment import DetectionLinker
from tools.interactive.behaveagent_pose.core import (
    _greedy_assignment,
    _observation_center,
)
from tools.interactive.behaveagent_pose.unordered_slots import UnorderedSlotMixin


class BehaveAgentLinkerMixin(UnorderedSlotMixin):
    def _match_gate_px(self) -> float:
        configured = float(getattr(self, "track_max_step_px", 180.0))
        anchor_gate = float(getattr(self, "_active_track_max_step_px", configured))
        object_side = float(getattr(self, "_default_crop_side", 0.0) or 0.0)
        object_gate = object_side * max(0.0, float(getattr(self, "track_match_object_frac", 0.30)))
        floor = max(0.0, float(getattr(self, "track_match_floor_px", 40.0)))
        cap = max(1.0, float(getattr(self, "track_match_cap_px", 120.0)))
        return float(min(cap, max(anchor_gate, floor, object_gate)))

    def _reacquire_ambiguity_margin_px(self, configured_floor_px: float) -> float:
        """How much better the best reacquire must be than the runner-up.

        Auto-scaled off the already-calibrated match gate (object-size + observed
        anchor-motion derived) so it needs no per-video tuning: the runner-up must
        be at least ~20% of a typical step worse, with the configured value as a
        floor. When two identical animals emerge from contact and both sit near the
        same detection, the margin is small -> the reacquire is treated as
        ambiguous and skipped rather than guessed (avoiding an identity swap).
        """
        return max(float(configured_floor_px), 0.20 * self._match_gate_px())

    def _multiobject_stat(self, key: str, amount: int = 1) -> None:
        diag = getattr(self, "_multiobject_tracking_diag", None)
        if not isinstance(diag, dict):
            return
        diag[key] = int(diag.get(key, 0)) + int(amount)

    def _duplicate_track_distance_px(self) -> float:
        if not bool(getattr(self, "occlusion_missing_over_duplicate", True)):
            return 0.0
        object_side = float(getattr(self, "_default_crop_side", 0.0) or 0.0)
        value = max(
            max(0.0, float(getattr(self, "duplicate_track_distance_floor_px", 12.0))),
            object_side * max(0.0, float(getattr(self, "duplicate_track_distance_frac", 0.18))),
        )
        cap = float(getattr(self, "duplicate_track_distance_cap_px", 24.0))
        if cap > 0:
            value = min(value, cap)
        return float(value)

    def _equivalent_edges(self, size: int) -> list[list[tuple[int, int]]]:
        """Group distances that cannot depend on the order of anonymous landmarks."""
        representative = {
            i: min(group) for group in getattr(self, "_unordered_keypoint_groups", []) for i in group
        }
        classes = {}
        for pair in combinations(range(size), 2):
            edge = tuple(sorted(representative.get(i, i) for i in pair))
            classes.setdefault(edge, []).append(pair)
        return list(classes.values())

    def _fit_duplicate_keypoint_guard(self, coords: np.ndarray, groups: list[list[int]]) -> dict:
        """Calibrate duplicate-keypoint suppression from labeled geometry.

        The guard is only meant to catch collapsed channels, not naturally close
        keypoints. Thresholds are therefore learned per within-object keypoint
        pair from GT distances and reused for every instance with the same local
        keypoint layout.
        """
        thresholds: dict[tuple[int, int], float] = {}
        diag = {
            "enabled": False,
            "threshold_source": "gt_calibrated",
            "active": [],
            "rejected": [],
            "frac": float(getattr(self, "duplicate_keypoint_guard_frac", 0.35)),
            "percentile": float(getattr(self, "duplicate_keypoint_guard_percentile", 5.0)),
            "min_samples": int(getattr(self, "duplicate_keypoint_guard_min_samples", 3)),
        }
        if coords.ndim != 3 or not groups:
            diag["reason"] = "shape_mismatch_or_no_groups"
            self._duplicate_keypoint_guard_thresholds = {}
            self._duplicate_keypoint_guard_diag = diag
            return diag
        group_len = len(groups[0])
        if group_len < 2 or any(len(group) != group_len for group in groups):
            diag["reason"] = "incompatible_group_layout"
            self._duplicate_keypoint_guard_thresholds = {}
            self._duplicate_keypoint_guard_diag = diag
            return diag

        min_samples = max(1, int(diag["min_samples"]))
        frac = max(0.0, float(diag["frac"]))
        percentile = min(50.0, max(0.0, float(diag["percentile"])))
        for edges in self._equivalent_edges(group_len):
            distances = []
            for group in groups:
                for a, b in edges:
                    if not (0 <= group[a] < coords.shape[1] and 0 <= group[b] < coords.shape[1]):
                        continue
                    dist = np.linalg.norm(coords[:, group[a]] - coords[:, group[b]], axis=1)
                    distances.append(dist[np.isfinite(dist) & (dist > 0)])
            values = np.concatenate(distances) if distances else np.empty(0)
            samples = len(values)
            low = float(np.percentile(values, percentile)) if samples >= min_samples else 0.0
            threshold = low * frac
            for pair in edges:
                item = {"local_indices": list(pair), "samples": samples, "pooled_pairs": len(edges)}
                if samples < min_samples:
                    diag["rejected"].append({**item, "reason": "insufficient_samples"})
                elif not np.isfinite(threshold) or threshold <= 0:
                    diag["rejected"].append({**item, "p_low_px": low, "reason": "nonpositive_threshold"})
                else:
                    thresholds[pair] = threshold
                    diag["active"].append({**item, "p_low_px": low, "threshold_px": threshold})
        diag["active_count"] = int(len(thresholds))
        diag["enabled"] = bool(thresholds)
        if not thresholds:
            diag["reason"] = "no_active_pairs"
        self._duplicate_keypoint_guard_thresholds = thresholds
        self._duplicate_keypoint_guard_diag = diag
        return diag

    def _load_duplicate_keypoint_guard_from_diagnostics(self, diagnostics: dict) -> dict:
        diag = dict((diagnostics or {}).get("duplicate_keypoint_guard") or {})
        thresholds: dict[tuple[int, int], float] = {}
        for item in diag.get("active") or []:
            try:
                pair = item.get("local_indices")
                threshold = float(item.get("threshold_px"))
                if len(pair) != 2 or not np.isfinite(threshold) or threshold <= 0.0:
                    continue
                a, b = sorted([int(pair[0]), int(pair[1])])
                thresholds[(a, b)] = threshold
            except Exception:
                continue
        if thresholds:
            diag["enabled"] = True
            diag["active_count"] = int(len(thresholds))
            diag.setdefault("threshold_source", "gt_calibrated")
        else:
            diag = {
                "enabled": False,
                "threshold_source": "gt_calibrated",
                "reason": "missing_saved_calibration",
            }
        self._duplicate_keypoint_guard_thresholds = thresholds
        self._duplicate_keypoint_guard_diag = diag
        return diag

    def _event_occlusion_distance_px(self) -> float:
        if not bool(getattr(self, "event_occlusion_memory_enabled", True)):
            return 0.0
        object_side = float(getattr(self, "_default_crop_side", 0.0) or 0.0)
        value = max(
            max(0.0, float(getattr(self, "event_occlusion_distance_floor_px", 35.0))),
            object_side * max(0.0, float(getattr(self, "event_occlusion_distance_frac", 0.55))),
        )
        cap = float(getattr(self, "event_occlusion_distance_cap_px", 90.0))
        if cap > 0:
            value = min(value, cap)
        return float(value)

    def _event_reacquire_gate_px(self, frame_gap: int) -> float:
        base = float(self._match_gate_px())
        gap = max(1, int(frame_gap))
        gap_cap = 12
        extra_gap = max(0, min(gap - 1, gap_cap))
        step_px = max(0.0, float(getattr(self, "_active_track_max_step_px", base)))
        value = base + step_px * 0.50 * float(extra_gap)
        cap = max(base, float(getattr(self, "event_occlusion_reacquire_gate_cap_px", 220.0)))
        value = min(value, cap)
        return float(max(base, value))

    def _lost_reacquire_gate_px(self, frame_gap: int) -> float:
        base = float(self._match_gate_px())
        gap = max(1, int(frame_gap))
        gap_cap = max(1, int(getattr(self, "lost_track_reacquire_gap_cap", 12)))
        extra_gap = max(0, min(gap - 1, gap_cap))
        step_px = max(0.0, float(getattr(self, "_active_track_max_step_px", base)))
        step_frac = max(0.0, float(getattr(self, "lost_track_reacquire_step_frac", 0.50)))
        value = base + step_px * step_frac * float(extra_gap)
        cap = max(
            base,
            float(
                getattr(
                    self,
                    "lost_track_reacquire_gate_cap_px",
                    getattr(self, "event_occlusion_reacquire_gate_cap_px", 220.0),
                )
            ),
        )
        return float(max(base, min(value, cap)))

    def _single_track_start_min_confidence(self) -> float:
        """Detector score a single-individual track needs to start or to be reacquired far away.

        Continuing a track may use weak detections (an occluded animal); starting one on a weak
        detection puts the only track on clutter, and the real individual is then rejected as
        too far away until the track memory expires.
        """
        value = float(getattr(self, "single_track_start_min_confidence", 0.3))
        return max(value, float(getattr(self, "center_min_confidence", 0.0)))

    def _near_non_target_site(self, point: np.ndarray, sites: list) -> bool:
        radius = float(self._match_gate_px())
        return any(float(np.linalg.norm(point - site)) <= radius for site in sites)

    def _confirm_single_track_far_reacquire(
        self,
        n_tracks: int,
        track_idx: int,
        frame_idx: int,
        center: np.ndarray,
        far_candidates: dict,
        score: float = 1.0,
        non_target_sites: list | None = None,
    ) -> bool:
        """Accept a far detection for a lost track only when it cannot be another individual.

        The reacquire distance gate keeps the tracks of different individuals apart. A group
        with one track has no identity to protect, and an individual that moved far while
        undetected (an object entering the view, an animal missed for a few seconds) would
        otherwise be rejected until its memory expires. A confident detection reported at the
        same place in several consecutive frames is accepted instead. A single stray detection,
        a weak one, or one at a place already shown to hold something else (a detection made
        while the individual was confidently tracked elsewhere) is not.
        """
        if int(n_tracks) != 1 or not bool(getattr(self, "single_track_far_reacquire_enabled", True)):
            return False
        point = np.asarray(center, dtype=np.float32)
        if point.shape != (2,) or np.isnan(point).any():
            return False
        if float(score) < self._single_track_start_min_confidence():
            far_candidates.pop(int(track_idx), None)
            return False
        if non_target_sites and self._near_non_target_site(point, non_target_sites):
            far_candidates.pop(int(track_idx), None)
            self._multiobject_stat("lost_track_far_reacquire_non_target_site")
            return False
        needed = max(1, int(getattr(self, "single_track_far_reacquire_confirm_frames", 3)))
        previous = far_candidates.get(int(track_idx))
        count = 1
        if (
            previous is not None
            and int(frame_idx) - int(previous[0]) == 1
            and float(np.linalg.norm(point - previous[1])) <= float(self._match_gate_px())
        ):
            count = int(previous[2]) + 1
        far_candidates[int(track_idx)] = (int(frame_idx), point.copy(), count)
        return count >= needed

    def _predict_track_center(
        self, center: np.ndarray, velocity: np.ndarray, frame_gap: int = 1
    ) -> np.ndarray:
        ctr = np.asarray(center, dtype=np.float32)
        vel = np.asarray(velocity, dtype=np.float32)
        if ctr.shape != (2,) or vel.shape != (2,) or np.isnan(ctr).any() or np.isnan(vel).any():
            return np.array([np.nan, np.nan], dtype=np.float32)
        speed = float(np.linalg.norm(vel))
        max_step = max(1.0, float(getattr(self, "_active_track_max_step_px", self._match_gate_px())))
        if speed > max_step:
            vel = vel * np.float32(max_step / max(speed, 1e-6))
        gap_cap = 12
        gap = max(1, min(int(frame_gap), gap_cap))
        return (ctr + vel * np.float32(gap)).astype(np.float32)

    @staticmethod
    def _valid_xy(point: np.ndarray) -> bool:
        arr = np.asarray(point, dtype=np.float32)
        return arr.shape == (2,) and not bool(np.isnan(arr).any())

    @staticmethod
    def _unit_vector(vector: np.ndarray) -> np.ndarray:
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if arr.shape != (2,) or not np.isfinite(norm) or norm < 1e-6:
            return np.array([0.0, 0.0], dtype=np.float32)
        return (arr / np.float32(norm)).astype(np.float32)

    def _track_seed_point(
        self,
        track_idx: int,
        group: list[int],
        last_slot_pos: np.ndarray,
        last_center: np.ndarray,
    ) -> np.ndarray:
        center_local = None
        if 0 <= int(track_idx) < len(getattr(self, "_center_keypoint_local_indices", [])):
            center_local = self._center_keypoint_local_indices[int(track_idx)]
        if center_local is not None and 0 <= int(center_local) < last_slot_pos.shape[1]:
            pt = np.asarray(last_slot_pos[int(track_idx), int(center_local)], dtype=np.float32)
            if self._valid_xy(pt):
                return pt
        pts = np.asarray(last_slot_pos[int(track_idx)], dtype=np.float32)
        valid = ~np.isnan(pts).any(axis=1) if pts.ndim == 2 else np.zeros(0, dtype=bool)
        if np.any(valid):
            return pts[valid].mean(axis=0).astype(np.float32)
        ctr = np.asarray(last_center[int(track_idx)], dtype=np.float32)
        if self._valid_xy(ctr):
            return ctr
        return np.array([np.nan, np.nan], dtype=np.float32)

    def _record_occlusion_memory_event(self, kind: str, frame_idx: int, **values) -> None:
        events = getattr(self, "_occlusion_memory_events", None)
        if not isinstance(events, list):
            return
        limit = max(0, int(getattr(self, "identity_debug_event_limit", 200)))
        if len(events) >= limit:
            return
        item: dict = {"kind": str(kind), "frame": int(frame_idx)}
        for key, value in values.items():
            if isinstance(value, np.ndarray):
                item[key] = value.astype(float).tolist()
            elif isinstance(value, (np.integer, int)):
                item[key] = int(value)
            elif isinstance(value, (np.floating, float)):
                val = float(value)
                item[key] = val if np.isfinite(val) else None
            elif isinstance(value, (list, tuple)):
                out = []
                for v in value:
                    if isinstance(v, np.ndarray):
                        out.append(v.astype(float).tolist())
                    elif isinstance(v, (np.integer, int)):
                        out.append(int(v))
                    elif isinstance(v, (np.floating, float)):
                        fv = float(v)
                        out.append(fv if np.isfinite(fv) else None)
                    else:
                        out.append(v)
                item[key] = out
            else:
                item[key] = value
        events.append(item)

    def _assign_hints_to_centers(
        self,
        centers: list[np.ndarray],
        hints: list[np.ndarray],
    ) -> list[tuple[np.ndarray | None, float]]:
        matches: list[tuple[np.ndarray | None, float]] = [(None, 0.0) for _ in centers]
        if not centers or not hints:
            return matches
        valid_centers = [
            np.asarray(center, dtype=np.float32)
            for center in centers
            if np.asarray(center, dtype=np.float32).shape == (2,)
            and not np.isnan(np.asarray(center, dtype=np.float32)).any()
        ]
        valid_hints = [
            np.asarray(hint, dtype=np.float32)
            for hint in hints
            if np.asarray(hint, dtype=np.float32).shape == (2,)
            and not np.isnan(np.asarray(hint, dtype=np.float32)).any()
        ]
        if len(valid_centers) != len(centers) or not valid_hints:
            return matches
        cost = np.full((len(valid_hints), len(valid_centers)), 1e9, dtype=np.float64)
        for row, hint in enumerate(valid_hints):
            for col, center in enumerate(valid_centers):
                cost[row, col] = float(np.linalg.norm(hint - center))
        gate = max(1.0, float(self._match_gate_px()))
        assigned = 0
        for row, col in self._linear_assignment(cost):
            dist = float(cost[int(row), int(col)])
            if dist > gate:
                continue
            matches[int(col)] = (valid_hints[int(row)], dist)
            assigned += 1
        self._multiobject_stat("one_to_one_hint_assignments", assigned)
        return matches

    def _link_detections(
        self,
        detections_by_frame: list[list[dict]],
        groups: list[list[int]],
        total_labels: int,
        anchor_coords: np.ndarray | None = None,
        object_boxes: np.ndarray | None = None,
        *,
        raw_groups: list[list[int]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        linker = DetectionLinker(self, groups, len(detections_by_frame), total_labels, raw_groups=raw_groups)
        return linker.link(detections_by_frame, anchor_coords, object_boxes)

    def _repair_identity_swaps(
        self, coords: np.ndarray, conf: np.ndarray, groups: list[list[int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Offline geometric re-association of interchangeable (identical) instances.

        The online linker assigns instance identity frame-by-frame and cannot undo
        a wrong assignment once committed (a swap persists, or jitters for a few
        frames). This pass re-resolves identity over the whole trajectory using
        only the instance center: each frame it Hungarian-matches the instance
        centers to where each identity actually was, and relabels when exchanging
        two instances is clearly smoother than keeping the current labels (by an
        auto-derived margin). It runs forward AND backward and applies only the
        relabels both directions agree on, so genuinely ambiguous frames (a tight
        huddle) are left untouched rather than guessed. Pure geometry, so it works
        for any object type and any number of identical instances.
        """
        try:
            from scipy.optimize import linear_sum_assignment
        except Exception:
            return coords, conf
        n = len(groups)
        n_frames = int(coords.shape[0])
        if n < 2 or n_frames < 3:
            return coords, conf
        center_local = getattr(self, "_center_keypoint_local_indices", []) or []
        centers = np.full((n_frames, n, 2), np.nan, dtype=np.float32)
        for i, group in enumerate(groups):
            ci = center_local[i] if i < len(center_local) else None
            channels = [group[int(ci)]] if ci is not None and 0 <= int(ci) < len(group) else list(group)
            points = coords[:, channels]
            scores = conf[:, channels]
            # A partial coordinate or unobserved slot cannot locate the animal.
            # Leave the center missing when no complete observation supports it.
            observed = np.isfinite(points).all(axis=-1) & np.isfinite(scores) & (scores > 0)
            total = np.where(observed[..., None], points, 0).sum(axis=1)
            count = observed.sum(axis=1, keepdims=True)
            np.divide(total, count, out=centers[:, i], where=count > 0)
        # A swap is a discontinuity much larger than the typical inter-frame step,
        # so derive the relabel margin from the motion itself (no manual tuning).
        step = np.linalg.norm(np.diff(centers, axis=0), axis=2)
        finite = step[np.isfinite(step)]
        median_step = float(np.median(finite)) if finite.size else 5.0
        margin = max(8.0, 3.0 * median_step)
        max_gap = 12
        identity = np.arange(n, dtype=np.int64)

        def _pass(seq: np.ndarray) -> np.ndarray:
            order = np.tile(identity, (n_frames, 1))
            anchor = np.full((n, 2), np.nan, dtype=np.float32)
            anchor_t = np.full(n, -(10**9), dtype=np.int64)
            cur = identity.copy()
            for t in range(n_frames):
                pos = seq[t]
                # Only re-resolve when every instance is observed and every identity
                # has a recent anchor — the unambiguous case where a swap actually shows.
                if (
                    bool(np.isfinite(pos).all())
                    and bool(np.isfinite(anchor).all())
                    and bool(np.all((t - anchor_t) <= max_gap))
                ):
                    cost = np.linalg.norm(anchor[:, None, :] - pos[None, :, :], axis=2).astype(np.float64)
                    rows, cols = linear_sum_assignment(cost)
                    best = cur.copy()
                    for r, c in zip(rows, cols):
                        best[int(r)] = int(c)
                    best_cost = float(sum(cost[o, int(best[o])] for o in range(n)))
                    cur_cost = float(sum(cost[o, int(cur[o])] for o in range(n)))
                    if not np.array_equal(best, cur) and best_cost + margin < cur_cost:
                        cur = best
                order[t] = cur
                for o in range(n):
                    c = int(cur[o])
                    if np.isfinite(pos[c]).all():
                        anchor[o] = pos[c]
                        anchor_t[o] = t
            return order

        order_f = _pass(centers)
        order_b = _pass(centers[::-1])[::-1]
        final = np.tile(identity, (n_frames, 1))
        agree = np.all(order_f == order_b, axis=1)
        final[agree] = order_f[agree]

        relabeled = np.any(final != identity, axis=1)
        if not bool(relabeled.any()):
            return coords, conf
        new_coords = coords.copy()
        new_conf = conf.copy()
        for t in np.where(relabeled)[0]:
            perm = final[int(t)]
            for out_i in range(n):
                src = int(perm[out_i])
                if src == out_i:
                    continue
                dst = list(groups[out_i])
                src_labels = list(groups[src])
                m = min(len(dst), len(src_labels))
                new_coords[int(t), dst[:m], :] = coords[int(t), src_labels[:m], :]
                new_conf[int(t), dst[:m]] = conf[int(t), src_labels[:m]]
        self._identity_swap_repaired_frames = int(getattr(self, "_identity_swap_repaired_frames", 0)) + int(
            relabeled.sum()
        )
        return new_coords, new_conf

    def _match_keypoints_for_overwrite(
        self,
        track_points: np.ndarray,
        anchor_points: np.ndarray,
    ) -> tuple[float, list[tuple[int, int]]]:
        """Match anchor keypoints to tracked slots without trusting VLM labels.

        Returns (mean_cost, pairs), where each pair is
        (track_local_index, anchor_local_index).
        """
        track_valid = ~np.isnan(track_points).any(axis=1)
        anchor_valid = ~np.isnan(anchor_points).any(axis=1)
        if not np.any(track_valid) or not np.any(anchor_valid):
            return 1e9, []
        track_idx = np.where(track_valid)[0]
        anchor_idx = np.where(anchor_valid)[0]
        diff = track_points[track_idx][:, None, :] - anchor_points[anchor_idx][None, :, :]
        cost = np.linalg.norm(diff, axis=-1)
        pairs: list[tuple[int, int]] = []
        costs: list[float] = []
        for r, c in self._linear_assignment(cost):
            local_track = int(track_idx[int(r)])
            local_anchor = int(anchor_idx[int(c)])
            pairs.append((local_track, local_anchor))
            costs.append(float(cost[int(r), int(c)]))
        if not costs:
            return 1e9, []
        return float(np.mean(costs)), pairs

    def _overwrite_aligned_anchors(
        self,
        dense_coords: np.ndarray,
        confidence: np.ndarray,
        anchor_coords: np.ndarray,
        groups: list[list[int]],
    ):
        keypoint_order_fixed = bool(getattr(self, "keypoint_order_fixed", True))
        if len(groups) <= 1:
            n_frames = anchor_coords.shape[0]
            for frame_idx in range(n_frames):
                anchor_frame = anchor_coords[frame_idx]
                anchor_valid = ~np.isnan(anchor_frame).any(axis=1)
                if not np.any(anchor_valid):
                    continue
                if keypoint_order_fixed:
                    if getattr(self, "_unordered_keypoint_groups", []):
                        pairs = self._overwrite_pairs_with_unordered_groups(
                            dense_coords[frame_idx],
                            anchor_frame,
                            anchor_valid,
                        )
                        for slot_idx, anchor_idx in pairs:
                            if anchor_idx < anchor_frame.shape[0] and slot_idx < dense_coords.shape[1]:
                                dense_coords[frame_idx, slot_idx] = anchor_frame[anchor_idx]
                                confidence[frame_idx, slot_idx] = 1.0
                    else:
                        dense_coords[frame_idx, anchor_valid] = anchor_frame[anchor_valid]
                        confidence[frame_idx, anchor_valid] = 1.0
                    continue
                dense_frame = dense_coords[frame_idx]
                dense_valid = ~np.isnan(dense_frame).any(axis=1)
                if not np.any(dense_valid):
                    dense_coords[frame_idx, anchor_valid] = anchor_frame[anchor_valid]
                    confidence[frame_idx, anchor_valid] = 1.0
                    continue
                a_idx = np.where(anchor_valid)[0]
                d_idx = np.where(dense_valid)[0]
                diff = anchor_frame[a_idx][:, None, :] - dense_frame[d_idx][None, :, :]
                cost = np.linalg.norm(diff, axis=-1)
                used_anchors: set[int] = set()
                used_slots: set[int] = set()
                for r, c in self._linear_assignment(cost):
                    a_pos = int(a_idx[int(r)])
                    s_pos = int(d_idx[int(c)])
                    dense_coords[frame_idx, s_pos] = anchor_frame[a_pos]
                    confidence[frame_idx, s_pos] = 1.0
                    used_anchors.add(a_pos)
                    used_slots.add(s_pos)
                spare_slots = [s for s in range(anchor_frame.shape[0]) if s not in used_slots]
                spare_anchors = [a for a in a_idx if a not in used_anchors]
                for s, a in zip(spare_slots, spare_anchors):
                    dense_coords[frame_idx, s] = anchor_frame[a]
                    confidence[frame_idx, s] = 1.0
            return

        n_tracks = len(groups)
        for frame_idx in range(anchor_coords.shape[0]):
            track_pose = []
            anchor_pose = []
            for group in groups:
                track_pose.append(dense_coords[frame_idx, group, :])
                anchor_pose.append(anchor_coords[frame_idx, group, :])
            track_pose_arr = np.asarray(track_pose, dtype=np.float32)
            anchor_pose_arr = np.asarray(anchor_pose, dtype=np.float32)
            anchor_valid = ~np.isnan(anchor_pose_arr).any(axis=2)
            if not np.any(anchor_valid):
                continue
            track_valid = ~np.isnan(track_pose_arr).any(axis=2)
            cost = np.full((n_tracks, n_tracks), 1e9, dtype=np.float64)
            keypoint_pairs: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for ti in range(n_tracks):
                for ai in range(n_tracks):
                    if keypoint_order_fixed:
                        tv = track_valid[ti]
                        av = anchor_valid[ai]
                        if np.any(tv) and np.any(av):
                            center_idx = None
                            center_indices = getattr(self, "_center_keypoint_local_indices", [])
                            if 0 <= int(ti) < len(center_indices):
                                center_idx = center_indices[int(ti)]
                            t_center = _observation_center(track_pose_arr[ti], tv, center_idx)
                            a_center = _observation_center(anchor_pose_arr[ai], av, center_idx)
                            if not np.isnan(t_center).any() and not np.isnan(a_center).any():
                                cost[ti, ai] = float(np.linalg.norm(t_center - a_center))
                    else:
                        pair_cost, pairs = self._match_keypoints_for_overwrite(
                            track_pose_arr[ti],
                            anchor_pose_arr[ai],
                        )
                        if pairs:
                            cost[ti, ai] = pair_cost
                            keypoint_pairs[(ti, ai)] = pairs
            assignments = self._linear_assignment(cost)
            for track_idx, anchor_idx in assignments:
                if cost[track_idx, anchor_idx] >= 1e9:
                    continue
                group = groups[track_idx]
                pts = anchor_pose_arr[anchor_idx]
                if keypoint_order_fixed:
                    if getattr(self, "_unordered_keypoint_groups", []):
                        pairs = self._overwrite_pairs_with_unordered_groups(
                            track_pose_arr[track_idx],
                            pts,
                            anchor_valid[anchor_idx],
                        )
                    else:
                        pairs = [(idx, idx) for idx in range(min(len(group), pts.shape[0]))]
                else:
                    pairs = keypoint_pairs.get((track_idx, anchor_idx), [])
                for local_track, local_anchor in pairs:
                    if local_track >= len(group) or local_anchor >= pts.shape[0]:
                        continue
                    if not anchor_valid[anchor_idx, local_anchor]:
                        continue
                    label_idx = group[local_track]
                    dense_coords[frame_idx, label_idx] = pts[local_anchor]
                    confidence[frame_idx, label_idx] = 1.0

    def _apply_anchor_proximity_guard(
        self,
        dense_coords: np.ndarray,
        confidence: np.ndarray,
        anchor_coords: np.ndarray,
    ) -> dict:
        if (
            bool(getattr(self, "_active_permutation_invariant", False))
            and int(getattr(self, "_active_instance_count", 1)) > 1
        ):
            return {
                "enabled": False,
                "reason": "permutation_invariant_multiobject",
                "rejected_points": 0,
            }
        window = int(getattr(self, "anchor_proximity_window", 5))
        if window <= 0:
            return {"enabled": False, "reason": "window<=0", "rejected_points": 0}
        if dense_coords.ndim != 3 or anchor_coords.ndim != 3:
            return {"enabled": False, "reason": "shape_mismatch", "rejected_points": 0}
        n_frames = min(dense_coords.shape[0], anchor_coords.shape[0])
        n_keypoints = min(dense_coords.shape[1], anchor_coords.shape[1])
        rejected = 0
        checked = 0
        for keypoint_idx in range(n_keypoints):
            anchor_valid = ~np.isnan(anchor_coords[:n_frames, keypoint_idx, :]).any(axis=1)
            anchor_frames = np.where(anchor_valid)[0]
            for anchor_frame in anchor_frames:
                start = max(0, int(anchor_frame) - window)
                end = min(n_frames, int(anchor_frame) + window + 1)
                anchor_point = anchor_coords[int(anchor_frame), keypoint_idx]
                for frame_idx in range(start, end):
                    if frame_idx == int(anchor_frame):
                        continue
                    if np.isnan(dense_coords[frame_idx, keypoint_idx]).any():
                        continue
                    delta = abs(int(frame_idx) - int(anchor_frame))
                    limit = self._anchor_proximity_limit_px(delta)
                    dist = float(np.linalg.norm(dense_coords[frame_idx, keypoint_idx] - anchor_point))
                    checked += 1
                    if dist > limit:
                        dense_coords[frame_idx, keypoint_idx] = np.nan
                        confidence[frame_idx, keypoint_idx] = 0.0
                        rejected += 1
        return {
            "enabled": True,
            "window": window,
            "checked_points": int(checked),
            "rejected_points": int(rejected),
            "multiplier": float(getattr(self, "anchor_proximity_multiplier", 2.0)),
            "floor_px": float(getattr(self, "anchor_proximity_floor_px", 35.0)),
            "cap_px": float(getattr(self, "anchor_proximity_cap_px", 100.0)),
        }

    def _apply_duplicate_track_guard(
        self,
        dense_coords: np.ndarray,
        confidence: np.ndarray,
        groups: list[list[int]],
    ) -> dict:
        thresholds = dict(getattr(self, "_duplicate_keypoint_guard_thresholds", {}) or {})
        if (
            not thresholds
            or dense_coords.ndim != 3
            or confidence.ndim != 2
            or dense_coords.shape[:2] != confidence.shape
            or not groups
        ):
            return {
                "enabled": False,
                "threshold_source": "gt_calibrated",
                "reason": "missing_calibration_or_shape_mismatch",
                "rejected_points": 0,
            }
        weak_ratio = max(0.0, float(getattr(self, "duplicate_track_weak_conf_ratio", 0.35)))
        rejected = 0
        weak_rejected = 0
        checked = 0
        # Older models measured equivalent distances independently. Use the
        # most conservative bound, even when their channel order has changed.
        for edges in self._equivalent_edges(len(groups[0])):
            if len(edges) > 1:
                bound = min(thresholds.get(edge, 0.0) for edge in edges)
                thresholds.update(dict.fromkeys(edges, bound))
        active_pairs = [
            (group[a], group[b], threshold)
            for group in groups
            for (a, b), threshold in sorted(thresholds.items())
            if 0 <= a < b < len(group)
            and threshold > 0
            and 0 <= group[a] < dense_coords.shape[1]
            and 0 <= group[b] < dense_coords.shape[1]
        ]
        if not active_pairs:
            return {
                "enabled": False,
                "threshold_source": "gt_calibrated",
                "reason": "no_pairs_for_layout",
                "rejected_points": 0,
            }

        # Most frames have no collisions. Keep only close pairs for ordered
        # resolution so a point already rejected cannot suppress another.
        nearby: dict[int, list[tuple[float, int, int]]] = {}
        for i, j, threshold in active_pairs:
            distances = np.linalg.norm(dense_coords[:, i] - dense_coords[:, j], axis=1)
            for frame_idx in np.flatnonzero(distances < threshold):
                nearby.setdefault(int(frame_idx), []).append((float(distances[frame_idx]), i, j))
        for frame_idx, pairs in nearby.items():
            for _dist, i, j in sorted(pairs, key=lambda item: item[0]):
                if np.isnan(dense_coords[frame_idx, i]).any() or np.isnan(dense_coords[frame_idx, j]).any():
                    continue
                checked += 1
                ci = float(confidence[frame_idx, i])
                cj = float(confidence[frame_idx, j])
                low_idx = i if ci <= cj else j
                low_conf = min(ci, cj)
                high_conf = max(ci, cj)
                weak_duplicate = low_conf <= max(
                    float(self.keypoint_min_confidence) + 1e-6, high_conf * weak_ratio
                )
                if not weak_duplicate:
                    continue
                dense_coords[frame_idx, low_idx] = np.nan
                confidence[frame_idx, low_idx] = 0.0
                rejected += 1
                weak_rejected += 1
        return {
            "enabled": True,
            "threshold_source": "gt_calibrated",
            "active_pair_count": int(len(active_pairs)),
            "weak_conf_ratio": float(weak_ratio),
            "checked_pairs": int(checked),
            "rejected_points": int(rejected),
            "weak_rejected_points": int(weak_rejected),
        }

    def _keypoint_candidate_near(
        self, detection: dict, local_idx: int, target_pos: np.ndarray, max_dist: float
    ):
        """Highest-confidence candidate peak for keypoint ``local_idx`` within
        ``max_dist`` of ``target_pos`` (frame coords), or None.

        Lets the decode recover the real keypoint when the global-argmax peak
        jumped to a spurious one: a competing peak that stayed near the previous
        position is chosen instead of dropping the keypoint to NaN. If no peak is
        near the prior (e.g. the keypoint is genuinely occluded), returns None so
        the caller NaNs it — preserving correct "disappear when hidden" behavior.
        """
        cands = detection.get("keypoint_candidates")
        if not isinstance(cands, (list, tuple)) or local_idx >= len(cands):
            return None
        rows = np.asarray(cands[local_idx], dtype=np.float32).reshape(-1, 3)
        best = None
        best_conf = -1.0
        for row in rows:
            xy = row[:2]
            if np.isnan(xy).any():
                continue
            if float(np.linalg.norm(xy - target_pos)) <= float(max_dist) and float(row[2]) > best_conf:
                best_conf = float(row[2])
                best = row
        return best

    def _prepare_detection_for_track(
        self,
        track_idx: int,
        detection: dict,
        last_slot_pos: np.ndarray,
        frame_gap: int | np.ndarray,
    ) -> dict:
        out = dict(detection)
        keypoints = np.asarray(detection.get("keypoints"), dtype=np.float32).copy()
        confidence = np.asarray(detection.get("confidence"), dtype=np.float32).copy()
        if keypoints.ndim != 2 or keypoints.shape[1] != 2:
            return out
        if confidence.shape[0] != keypoints.shape[0]:
            confidence = np.zeros(keypoints.shape[0], dtype=np.float32)

        center_idx = None
        if 0 <= int(track_idx) < len(getattr(self, "_center_keypoint_local_indices", [])):
            center_idx = self._center_keypoint_local_indices[int(track_idx)]
        center = np.asarray(detection.get("center", [np.nan, np.nan]), dtype=np.float32)
        if (
            center_idx is not None
            and 0 <= int(center_idx) < keypoints.shape[0]
            and center.shape == (2,)
            and not np.isnan(center).any()
            and (
                bool(detection.get("fallback", False))
                or bool(getattr(self, "_single_keypoint_detector_center_active", False))
                or getattr(self, "_pose_model", None) is None
            )
        ):
            idx = int(center_idx)
            keypoints[idx] = center
            if bool(detection.get("fallback", False)):
                confidence[idx] = max(
                    float(confidence[idx]),
                    float(detection.get("score", 0.0)),
                    float(self.fallback_keypoint_min_confidence),
                )
            else:
                confidence[idx] = max(
                    float(confidence[idx]),
                    float(detection.get("score", 0.0)),
                    float(self.center_min_confidence),
                )

        if last_slot_pos.shape[0] == keypoints.shape[0]:
            for local_idx in range(keypoints.shape[0]):
                if np.isnan(keypoints[local_idx]).any() or np.isnan(last_slot_pos[local_idx]).any():
                    continue
                if np.ndim(frame_gap) == 0:
                    gap = int(frame_gap)
                else:
                    gaps = np.asarray(frame_gap, dtype=np.int32)
                    gap = int(gaps[local_idx]) if local_idx < gaps.shape[0] else -1
                reset_gap = int(getattr(self, "keypoint_motion_gate_reset_gap", 30))
                if gap < 0 or (reset_gap > 0 and gap > reset_gap):
                    continue
                gate = self._keypoint_motion_gate_px(gap)
                if gate <= 0:
                    continue
                step = float(np.linalg.norm(keypoints[local_idx] - last_slot_pos[local_idx]))
                if step > gate:
                    # The global-argmax peak jumped implausibly far. Prefer a
                    # competing candidate peak that stayed near the previous
                    # position (the real keypoint the spurious peak outscored);
                    # only NaN it when no candidate is near the prior (genuine
                    # occlusion), which keeps the "disappear when hidden" behavior.
                    recovered = self._keypoint_candidate_near(
                        detection, local_idx, last_slot_pos[local_idx], gate
                    )
                    if recovered is not None:
                        keypoints[local_idx] = recovered[:2].astype(np.float32)
                        confidence[local_idx] = float(recovered[2])
                        self._keypoint_motion_recovered_count = (
                            int(getattr(self, "_keypoint_motion_recovered_count", 0)) + 1
                        )
                    else:
                        keypoints[local_idx] = np.nan
                        confidence[local_idx] = 0.0
                        self._keypoint_motion_reject_count = (
                            int(getattr(self, "_keypoint_motion_reject_count", 0)) + 1
                        )

        out["keypoints"] = keypoints
        out["confidence"] = confidence.astype(np.float32)
        return out

    @staticmethod
    def _write_detection(
        coords: np.ndarray,
        conf: np.ndarray,
        frame_idx: int,
        label_indices: list[int],
        detection: dict,
    ):
        keypoints = detection["keypoints"]
        confidence = detection["confidence"]
        for local_idx, label_idx in enumerate(label_indices):
            if local_idx >= keypoints.shape[0]:
                break
            if not np.isnan(keypoints[local_idx]).any():
                coords[frame_idx, label_idx] = keypoints[local_idx]
                conf[frame_idx, label_idx] = confidence[local_idx]

    def _stage_anchor_error_report(
        self,
        stage_coords: np.ndarray,
        anchor_coords: np.ndarray,
        label_order: list[str],
    ) -> dict:
        report: dict = {}
        n_frames = min(stage_coords.shape[0], anchor_coords.shape[0])
        n_labels = min(stage_coords.shape[1], anchor_coords.shape[1], len(label_order))
        for idx in range(n_labels):
            anchor_valid = ~np.isnan(anchor_coords[:n_frames, idx, :]).any(axis=1)
            pred_valid = ~np.isnan(stage_coords[:n_frames, idx, :]).any(axis=1)
            both = anchor_valid & pred_valid
            item = {
                "anchor_frames": int(anchor_valid.sum()),
                "predicted_anchor_frames": int(both.sum()),
                "overall_coverage": float(pred_valid.mean()) if n_frames > 0 else 0.0,
            }
            if np.any(both):
                err = np.linalg.norm(
                    stage_coords[:n_frames, idx, :][both] - anchor_coords[:n_frames, idx, :][both], axis=1
                )
                item.update(
                    {
                        "mean_px": float(np.mean(err)),
                        "p50_px": float(np.percentile(err, 50)),
                        "p95_px": float(np.percentile(err, 95)),
                        "max_px": float(np.max(err)),
                    }
                )
            report[str(label_order[idx])] = item
        return report

    def _local_keypoint_label(self, local_idx: int, groups: list[list[int]], label_order: list[str]) -> str:
        for group in groups:
            if 0 <= int(local_idx) < len(group):
                label_idx = int(group[int(local_idx)])
                if 0 <= label_idx < len(label_order):
                    return str(label_order[label_idx])
        return f"keypoint_{int(local_idx)}"

    @staticmethod
    def _error_stats(values: list[float]) -> dict:
        arr = np.asarray(values, dtype=np.float32)
        arr = arr[np.isfinite(arr)]
        out = {"n": int(arr.size)}
        if arr.size:
            out.update(
                {
                    "mean_px": float(np.mean(arr)),
                    "p50_px": float(np.percentile(arr, 50)),
                    "p90_px": float(np.percentile(arr, 90)),
                    "p95_px": float(np.percentile(arr, 95)),
                    "max_px": float(np.max(arr)),
                }
            )
        return out

    @staticmethod
    def _linear_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
        if cost.size == 0:
            return []
        try:
            from scipy.optimize import linear_sum_assignment

            rows, cols = linear_sum_assignment(cost)
            return [(int(r), int(c)) for r, c in zip(rows, cols)]
        except Exception:
            return _greedy_assignment(cost)
