"""Frame-by-frame identity assignment for a single pose tracking run."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from tools.interactive.behaveagent_pose.core import _fill_short_gaps, _PoseObservation

if TYPE_CHECKING:
    from tools.interactive.behaveagent_pose.backend import BehaveAgentPoseTracker


@dataclass
class _Frame:
    """Candidates and assignments shared by all passes over one frame."""

    index: int
    detections: list[dict]
    centers: np.ndarray
    candidates: list[int]
    used: np.ndarray
    assigned: set[int] = field(default_factory=set)
    accepted_centers: list[np.ndarray] = field(default_factory=list)


def _assignment_margin(cost: np.ndarray, row: int, col: int) -> float:
    """Smallest separation between the best two matches in either direction.

    Even nearby detections can be ambiguous as two animals separate after
    contact. Leave those identities unresolved until a later frame.
    """
    margin = np.inf
    for alternatives in (cost[row], cost[:, col]):
        values = np.sort(alternatives[np.isfinite(alternatives)])
        if values.size > 1:
            margin = min(margin, float(values[1] - values[0]))
    return margin


class DetectionLinker:
    """Link one sequence, retaining motion, slot and occlusion history across frames."""

    def __init__(
        self,
        tracker: BehaveAgentPoseTracker,
        groups: list[list[int]],
        n_frames: int,
        total_labels: int,
        *,
        raw_groups: list[list[int]] | None = None,
    ) -> None:
        self.tracker = tracker
        self.groups = groups
        self.total_labels = total_labels
        # A saved model keeps raw channel order until offline assignment.
        self.raw_groups = [np.asarray(group, dtype=int) for group in raw_groups or ()]
        self.n_tracks = len(self.groups)
        self.group_size = len(self.groups[0]) if self.groups else self.total_labels
        self.coords = np.full((n_frames, self.total_labels, 2), np.nan, dtype=np.float32)
        self.conf = np.zeros((n_frames, self.total_labels), dtype=np.float32)
        self.last_center = np.full((self.n_tracks, 2), np.nan, dtype=np.float32)
        self.last_velocity = np.zeros((self.n_tracks, 2), dtype=np.float32)
        self.last_slot_pos = np.full((self.n_tracks, self.group_size, 2), np.nan, dtype=np.float32)
        self.last_slot_center = np.full_like(self.last_slot_pos, np.nan)
        self.last_slot_frame_seen = np.full((self.n_tracks, self.group_size), -1, dtype=np.int32)
        self.object_local_side_template = np.full((self.n_tracks, self.group_size), np.nan, dtype=np.float32)
        self.last_frame_seen = np.full(self.n_tracks, -1, dtype=np.int32)
        self.initialized = np.zeros(self.n_tracks, dtype=bool)
        self.parked = np.zeros(self.n_tracks, dtype=bool)
        self.parked_peer = np.full(self.n_tracks, -1, dtype=np.int32)
        self.parked_axis = np.zeros((self.n_tracks, 2), dtype=np.float32)
        self.parked_seed_frame = np.full(self.n_tracks, -1, dtype=np.int32)
        self.parked_seed_point = np.full((self.n_tracks, 2), np.nan, dtype=np.float32)

        # A distant detection needs repeated support before it can resume a lone track.
        self.far_candidates: dict[int, tuple[int, np.ndarray, int]] = {}
        self.last_score = np.zeros(self.n_tracks, dtype=np.float32)
        self.non_target_sites: list[np.ndarray] = []
        self.single_track = self.n_tracks == 1 and bool(
            getattr(self.tracker, "single_track_far_reacquire_enabled", True)
        )

    def link(
        self,
        detections_by_frame: list[list[dict]],
        anchor_coords: np.ndarray | None,
        object_boxes: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Match visible animals before recovering missing ones or starting new tracks."""
        for index, detections in enumerate(detections_by_frame):
            self._expire_stale_parked(index)
            self._expire_stale_lost(index)
            if detections:
                frame = self._prepare_frame(index, detections)
                self._match_active(frame)
                self._recover_parked(frame)
                self._recover_lost(frame)
                self._remember_non_targets(frame)
                self._start_tracks(frame)
            if anchor_coords is not None and index < len(anchor_coords):
                boxes = (
                    object_boxes[index] if object_boxes is not None and index < len(object_boxes) else None
                )
                self._apply_anchors(index, anchor_coords[index], boxes)

        if bool(getattr(self.tracker, "_active_permutation_invariant", False)) and len(self.groups) >= 2:
            self.coords, self.conf = self.tracker._repair_identity_swaps(self.coords, self.conf, self.groups)

        for k in range(self.total_labels):
            before = self.coords[:, k, :].copy()
            self.coords[:, k, :] = _fill_short_gaps(self.coords[:, k, :], self.tracker.max_fill_gap)
            filled = np.isnan(before).any(axis=1) & ~np.isnan(self.coords[:, k, :]).any(axis=1)
            self.conf[filled, k] = 0.0
        return self.coords, self.conf

    def _prepare_frame(self, index: int, detections: list[dict]) -> _Frame:
        det_centers = np.stack([d["center"] for d in detections]).astype(np.float32)
        det_used = np.zeros(len(detections), dtype=bool)
        # All assignment passes, including new tracks, share the same eligibility rules.
        real_only = bool(getattr(self.tracker, "link_real_detections_only", True))
        min_score = float(getattr(self.tracker, "center_min_confidence", 0.0))
        scores = np.array([float(det.get("score", 0.0)) for det in detections])
        valid = np.isfinite(det_centers).all(axis=1) & np.isfinite(scores) & (scores >= min_score)
        candidate_indices = [
            idx
            for idx, det in enumerate(detections)
            if valid[idx] and (not real_only or not det.get("fallback", False))
        ]
        if real_only:
            skipped = int(len(detections) - len(candidate_indices))
            if skipped > 0:
                self.tracker._multiobject_stat("fallback_or_low_conf_link_candidates_skipped", skipped)
        return _Frame(index, detections, det_centers, candidate_indices, det_used)

    def _available_detections(self, frame: _Frame) -> list[int]:
        return [
            idx
            for idx in frame.candidates
            if not frame.used[idx]
            and not frame.detections[idx].get("fallback", False)
            and not self.tracker._center_is_duplicate(frame.centers[idx], frame.accepted_centers)
        ]

    def _ordered_assignments(self, cost: np.ndarray) -> list[tuple[int, int]]:
        """Match as many feasible pairs as possible, then minimize their total distance.

        An infinite edge is forbidden. The rectangular solver still fills every
        row or column, so one forbidden edge must cost more than all valid ones
        together. Drop those placeholders before updating any track.
        """
        valid = np.isfinite(cost)
        if not valid.any():
            return []
        if valid.all():
            matrix = cost
        else:
            penalty = (1.0 + float(cost[valid].max())) * (1 + min(cost.shape))
            matrix = np.where(valid, cost, penalty)
        pairs = self.tracker._linear_assignment(matrix)
        return sorted((p for p in pairs if valid[p]), key=lambda p: float(cost[p]))

    def _reject_duplicate(self, frame: _Frame, det_idx: int) -> bool:
        # Recovery candidates are collected together. A previous match in
        # the same pass may already have claimed this position.
        if not self.tracker._center_is_duplicate(frame.centers[det_idx], frame.accepted_centers):
            return False
        frame.used[det_idx] = True
        self.tracker._multiobject_stat("duplicate_link_assignments_rejected")
        return True

    def _match_active(self, frame: _Frame) -> None:
        active = np.flatnonzero(self.initialized & ~self.parked)
        if not active.size or not frame.candidates:
            return
        gate = self.tracker._match_gate_px()
        if len(active) == 1:
            track_idx = int(active[0])
            pred = self._track_prediction(track_idx, frame.index)
            # A single row needs only its nearest eligible candidate.
            best = None
            for det_idx in frame.candidates:
                distance = float(np.linalg.norm(pred - frame.detections[det_idx]["center"]))
                if distance <= gate and (best is None or distance < best[0]):
                    best = (distance, det_idx)
            if best is not None:
                self._assign(frame, track_idx, best[1])
            return

        centers = frame.centers[frame.candidates]
        distances = np.empty((len(active), len(centers)), dtype=np.float64)
        for row, track_idx in enumerate(active):
            pred = self._track_prediction(track_idx, frame.index)
            distances[row] = np.linalg.norm(centers - pred, axis=1)

        eligible = distances <= gate
        radius = self.tracker._event_occlusion_distance_px()
        if radius > 0:
            # Close detections belong to the nearest track. Apply that rule
            # before assignment so an impossible pairing cannot claim a row.
            closest = np.where(eligible, distances, np.inf).argmin(axis=0)
            shared = (eligible & (distances < radius)).any(axis=0)
            eligible[:, shared] &= np.arange(len(active))[:, None] == closest[shared]

        for row, col in self._ordered_assignments(np.where(eligible, distances, np.inf)):
            det_idx = frame.candidates[col]
            if self._reject_duplicate(frame, det_idx):
                continue
            if radius > 0:
                self._remember_competitors(frame, active, row, distances[:, col], radius)
            self._assign(frame, int(active[row]), det_idx)

    def _remember_competitors(
        self, frame: _Frame, active: np.ndarray, row: int, distances: np.ndarray, radius: float
    ) -> None:
        """Park unassigned tracks competing for a shared detection."""
        margin = max(0.0, float(getattr(self.tracker, "event_occlusion_competition_margin_px", 14.0)))
        competing = (distances < radius) & (distances - distances[row] < margin)
        competing[row] = False
        if not competing.any():
            return
        for other in np.flatnonzero(competing):
            track = int(active[other])
            if track not in frame.assigned:
                self._park_track(
                    track, int(active[row]), frame.index, "shared_detection", float(distances[other])
                )
        self.tracker._multiobject_stat("event_occlusion_shared_detection_frames")

    def _gate_recovery(
        self, cost: np.ndarray, distances: np.ndarray, gates: np.ndarray, event: str
    ) -> np.ndarray:
        """Exclude unreachable pairs from both the assignment and its ambiguity check."""
        eligible = np.isfinite(distances) & (distances <= gates[:, None])
        rejected = int((~eligible.any(axis=1)).sum())
        if rejected:
            self.tracker._multiobject_stat(event + "_attempts", rejected)
            self.tracker._multiobject_stat(event + "_rejected_gate", rejected)
        return np.where(eligible, cost, np.inf)

    def _recover_parked(self, frame: _Frame) -> None:
        parked_tracks = [
            track_idx
            for track_idx in np.where(self.initialized & self.parked)[0]
            if frame.index - int(self.last_frame_seen[track_idx])
            >= max(1, int(getattr(self.tracker, "event_occlusion_reacquire_min_gap", 2)))
            and frame.index - int(self.last_frame_seen[track_idx])
            <= max(1, int(getattr(self.tracker, "event_occlusion_reacquire_max_gap", 420)))
        ]
        available_dets = self._available_detections(frame)
        if not parked_tracks or not available_dets:
            return
        self.tracker._multiobject_stat("event_occlusion_reacquire_attempt_frames")
        recost = np.full((len(parked_tracks), len(available_dets)), np.inf, dtype=np.float64)
        raw_dist = np.full_like(recost, np.inf)
        gates = np.array(
            [
                self.tracker._event_reacquire_gate_px(frame.index - int(self.last_frame_seen[t]))
                for t in parked_tracks
            ]
        )
        for row, track_idx in enumerate(parked_tracks):
            pred = self._track_prediction(track_idx, frame.index)
            peer_idx = int(self.parked_peer[track_idx])
            peer_center = (
                self.last_center[peer_idx]
                if 0 <= peer_idx < self.n_tracks
                else np.array([np.nan, np.nan], dtype=np.float32)
            )
            axis = self.parked_axis[track_idx]
            axis_weight = max(0.0, float(getattr(self.tracker, "event_occlusion_axis_weight", 0.35)))
            for col, det_idx in enumerate(available_dets):
                det_center = frame.centers[det_idx]
                dist = float(np.linalg.norm(pred - det_center))
                raw_dist[row, col] = dist
                penalty = 0.0
                if self.tracker._valid_xy(peer_center) and float(np.linalg.norm(axis)) > 0.5:
                    side = float(np.dot(det_center - peer_center, axis))
                    if side < 0:
                        penalty += axis_weight * abs(side)
                recost[row, col] = dist + penalty
        recost = self._gate_recovery(recost, raw_dist, gates, "event_occlusion_reacquire")
        for row, col in self._ordered_assignments(recost):
            track_idx = int(parked_tracks[row])
            det_idx = int(available_dets[col])
            if not bool(self.parked[track_idx]) or bool(frame.used[det_idx]):
                continue
            gap = max(1, frame.index - int(self.last_frame_seen[track_idx]))
            gate = float(gates[row])
            dist = float(raw_dist[row, col])
            self.tracker._multiobject_stat("event_occlusion_reacquire_attempts")
            if self._reject_duplicate(frame, det_idx):
                continue
            margin = _assignment_margin(recost, row, col)
            min_margin = self.tracker._reacquire_ambiguity_margin_px(
                float(getattr(self.tracker, "event_occlusion_reacquire_margin_px", 8.0))
            )
            if np.isfinite(margin) and margin < min_margin:
                self.tracker._multiobject_stat("event_occlusion_reacquire_rejected_ambiguous")
                continue
            self._assign(frame, track_idx, det_idx)
            self.tracker._multiobject_stat("event_occlusion_reacquire_success")
            self.tracker._record_occlusion_memory_event(
                "event_occlusion_reacquire",
                frame.index,
                track=track_idx,
                detection=det_idx,
                gap=int(gap),
                distance_px=float(dist),
                gate_px=float(gate),
            )

    def _recover_lost(self, frame: _Frame) -> None:
        if not getattr(self.tracker, "lost_track_reacquire_enabled", True):
            return
        min_gap = max(1, int(getattr(self.tracker, "lost_track_reacquire_min_gap", 3)))
        max_gap = max(min_gap, int(getattr(self.tracker, "lost_track_reacquire_max_gap", 420)))
        lost_tracks = [
            track_idx
            for track_idx in np.where(self.initialized & ~self.parked)[0]
            if track_idx not in frame.assigned
            and frame.index - int(self.last_frame_seen[track_idx]) >= min_gap
            and frame.index - int(self.last_frame_seen[track_idx]) <= max_gap
            and self.tracker._valid_xy(self.last_center[track_idx])
        ]
        available_dets = self._available_detections(frame)
        if not lost_tracks or not available_dets:
            return
        self.tracker._multiobject_stat("lost_track_reacquire_attempt_frames")
        self.tracker._multiobject_stat("lost_track_reacquire_candidate_detections", len(available_dets))
        recost = np.full((len(lost_tracks), len(available_dets)), np.inf, dtype=np.float64)
        gates = np.array(
            [
                self.tracker._lost_reacquire_gate_px(frame.index - int(self.last_frame_seen[t]))
                for t in lost_tracks
            ]
        )
        for row, track_idx in enumerate(lost_tracks):
            pred = self._track_prediction(track_idx, frame.index)
            if np.isnan(pred).any():
                continue
            for col, det_idx in enumerate(available_dets):
                det = frame.detections[det_idx]
                dist = float(np.linalg.norm(pred - det["center"]))
                recost[row, col] = dist
        # A single animal can resume a distant track after repeated confirmation.
        if not self.single_track:
            recost = self._gate_recovery(recost, recost, gates, "lost_track_reacquire")
        for row, col in self._ordered_assignments(recost):
            track_idx = int(lost_tracks[row])
            det_idx = int(available_dets[col])
            if bool(frame.used[det_idx]) or track_idx in frame.assigned:
                continue
            if not bool(self.initialized[track_idx]) or bool(self.parked[track_idx]):
                continue
            gap = max(1, frame.index - int(self.last_frame_seen[track_idx]))
            gate = float(gates[row])
            dist = float(recost[row, col])
            self.tracker._multiobject_stat("lost_track_reacquire_attempts")
            if self._reject_duplicate(frame, det_idx):
                continue
            confirmed_far = False
            if dist > gate:
                confirmed_far = self.tracker._confirm_single_track_far_reacquire(
                    self.n_tracks,
                    track_idx,
                    frame.index,
                    frame.centers[det_idx],
                    self.far_candidates,
                    score=float(frame.detections[det_idx].get("score", 0.0)),
                    non_target_sites=self.non_target_sites,
                )
                if not confirmed_far:
                    self.tracker._multiobject_stat("lost_track_reacquire_rejected_gate")
                    continue
                self.tracker._multiobject_stat("lost_track_reacquire_confirmed_far")
            margin = _assignment_margin(recost, row, col)
            min_margin = self.tracker._reacquire_ambiguity_margin_px(
                float(getattr(self.tracker, "lost_track_reacquire_margin_px", 8.0))
            )
            if np.isfinite(margin) and margin < min_margin:
                self.tracker._multiobject_stat("lost_track_reacquire_rejected_ambiguous")
                continue
            self._assign(frame, track_idx, det_idx)
            self.tracker._multiobject_stat("lost_track_reacquire_success")
            self.far_candidates.pop(track_idx, None)
            self.tracker._record_occlusion_memory_event(
                "lost_track_reacquire",
                frame.index,
                track=track_idx,
                detection=det_idx,
                gap=int(gap),
                distance_px=float(dist),
                gate_px=float(gate),
                confirmed_far=bool(confirmed_far),
                margin_px=float(margin) if np.isfinite(margin) else None,
            )

    def _remember_non_targets(self, frame: _Frame) -> None:
        if not self.single_track or not self.initialized[0] or frame.index - int(self.last_frame_seen[0]) > 1:
            return
        start_floor = self.tracker._single_track_start_min_confidence()
        if self.last_score[0] < start_floor or not self.tracker._valid_xy(self.last_center[0]):
            return
        min_dist = 2.0 * float(self.tracker._match_gate_px())
        for det_idx in frame.candidates:
            det = frame.detections[det_idx]
            if frame.used[det_idx] or bool(det.get("fallback", False)):
                continue
            if float(det.get("score", 0.0)) < start_floor:
                continue
            point = frame.centers[det_idx]
            if float(np.linalg.norm(point - self.last_center[0])) <= min_dist:
                continue
            if not self.tracker._near_non_target_site(point, self.non_target_sites):
                self.non_target_sites.append(point.astype(np.float32).copy())
                self.tracker._multiobject_stat("single_track_non_target_sites")
                self.tracker._record_occlusion_memory_event(
                    "single_track_non_target_site",
                    frame.index,
                    position=point,
                    score=float(det.get("score", 0.0)),
                )

    def _start_tracks(self, frame: _Frame) -> None:
        for det_idx in frame.candidates:
            if frame.used[det_idx]:
                continue
            det = frame.detections[det_idx]
            if (
                self.single_track
                and float(det.get("score", 0.0)) < self.tracker._single_track_start_min_confidence()
            ):
                self.tracker._multiobject_stat("single_track_weak_start_rejected")
                continue
            free = np.where(~self.initialized)[0]
            if free.size == 0:
                break
            det_center = frame.centers[det_idx]
            if self.tracker._center_is_duplicate(det_center, frame.accepted_centers):
                frame.used[det_idx] = True
                self.tracker._multiobject_stat("duplicate_new_track_assignments_rejected")
                continue
            track_idx = int(free[0])
            self._assign(frame, track_idx, det_idx)

    def _assign(self, frame: _Frame, track_idx: int, det_idx: int) -> None:
        det = frame.detections[det_idx]
        det_center = frame.centers[det_idx]
        self.last_score[track_idx] = float(det.get("score", 0.0))
        old_center = self.last_center[track_idx].copy()
        old_frame = int(self.last_frame_seen[track_idx])
        self._write_and_update(track_idx, det, frame.index)
        if self.tracker._valid_xy(old_center) and old_frame >= 0:
            gap = max(1, frame.index - old_frame)
            observed_velocity = (det_center - old_center) / np.float32(float(gap))
            blend = 0.5 if bool(self.parked[track_idx]) else 0.3
            self.last_velocity[track_idx] = (
                np.float32(1.0 - blend) * self.last_velocity[track_idx]
                + np.float32(blend) * observed_velocity
            )
        else:
            self.last_velocity[track_idx] = 0.0
        self.last_center[track_idx] = det_center
        self.last_frame_seen[track_idx] = frame.index
        self.initialized[track_idx] = True
        self._unpark(track_idx)
        frame.used[det_idx] = True
        frame.assigned.add(track_idx)
        frame.accepted_centers.append(det_center.copy())

    def _raw_motion_priors(self, det: dict, prior: np.ndarray, gaps: np.ndarray) -> np.ndarray:
        """Give each raw measurement a distinct reachable prior without relabeling it."""
        if not self.raw_groups:
            return prior
        aligned = prior
        points = np.asarray(det["keypoints"], dtype=np.float32)
        scores = np.asarray(det["confidence"], dtype=np.float32)
        reset = int(self.tracker.keypoint_motion_gate_reset_gap)
        for group in self.raw_groups:
            age = int(gaps[group[0]])
            if age < 0 or (reset > 0 and age > reset):
                continue
            gate = self.tracker._keypoint_motion_gate_px(age)
            # If every measurement already fits its own prior, there is
            # a feasible one-to-one match and no reassignment is needed.
            if not np.any(np.linalg.norm(points[group] - prior[group], axis=1) > gate):
                continue
            if aligned is prior:
                aligned = prior.copy()
            current = group[np.isfinite(points[group]).all(axis=1) & (scores[group] > 0)]
            targets = group[np.lexsort((prior[group, 1], prior[group, 0]))]
            distances = np.linalg.norm(points[current, None] - prior[targets], axis=2)
            cost = np.where(distances <= gate, distances, np.inf)
            if det.get("keypoint_candidates") is not None:
                # At equal coverage, prefer more direct matches, then
                # shorter moves. A backup peak must also have its own prior.
                penalty = (len(group) + 1) * gate
                backups = [[] for _ in current]
                for i, j in zip(*np.nonzero(~np.isfinite(cost))):
                    peak = self.tracker._keypoint_candidate_near(det, current[i], prior[targets[j]], gate)
                    if peak is not None:
                        cost[i, j] = penalty + np.linalg.norm(peak[:2] - prior[targets[j]])
                        backups[i].append((j, *peak))

                # Identical primary peaks can have different backups. Stable
                # ranking below preserves this order only for exact ties.
                if any(backups):
                    order = sorted(range(len(current)), key=backups.__getitem__)
                    current, cost = current[order], cost[order]
            order = self.tracker._peak_order(points[current], scores[current])
            current, cost = current[order], cost[order]
            matches = self._ordered_assignments(cost)
            used = {i for i, _ in matches}
            taken = {j for _, j in matches}
            # Unmatched measurements face only unreachable remaining priors.
            # The normal per-point gate then rejects them or uses a fallback.
            unmatched = (i for i in range(len(current)) if i not in used)
            unused = (j for j in range(len(targets)) if j not in taken)
            for i, j in matches + list(zip(unmatched, unused)):
                aligned[current[i]] = prior[targets[j]]
        return aligned

    def _write_and_update(self, track_idx: int, det: dict, frame_idx: int) -> None:
        slot_gaps = np.full(self.group_size, -1, dtype=np.int32)
        seen = self.last_slot_frame_seen[track_idx]
        known = seen >= 0
        slot_gaps[known] = np.maximum(1, frame_idx - seen[known])
        prior = self.last_slot_pos[track_idx]
        if getattr(self.tracker, "_unordered_keypoint_groups", []):
            prior = prior.copy()
            reset = int(getattr(self.tracker, "keypoint_motion_gate_reset_gap", 30))
            if reset > 0:
                prior[slot_gaps > reset] = np.nan
            # Transport each landmark from its own last observation. Occluded
            # landmarks need the full displacement since they were last seen.
            centers = self.last_slot_center[track_idx]
            available = np.isfinite(centers).all(axis=1)
            prior[available] += np.asarray(det["center"]) - centers[available]
        permuted = self.tracker._permute_detection_to_slots(
            det,
            prior,
            frame_idx=frame_idx,
            object_local_side_template=self.object_local_side_template[track_idx],
        )
        prepared = self.tracker._prepare_detection_for_track(
            track_idx,
            permuted,
            self._raw_motion_priors(permuted, self.last_slot_pos[track_idx], slot_gaps),
            slot_gaps,
        )
        self.tracker._write_detection(self.coords, self.conf, frame_idx, self.groups[track_idx], prepared)
        kp = prepared.get("keypoints")
        if kp is not None:
            if permuted.get("ambiguous_slot_indices"):
                kp = kp.copy()
                kp[permuted["ambiguous_slot_indices"]] = np.nan
            valid = np.isfinite(kp).all(axis=1)
            # A single visible member could overwrite either prior. Keep the
            # last complete set for the motion check, with a shared gap age.
            # The partial observation is already in the output above.
            for group in self.raw_groups:
                complete = all(valid[i] and prepared["confidence"][i] > 0 for i in group)
                if not complete or any(np.array_equal(kp[i], kp[j]) for i, j in combinations(group, 2)):
                    valid[group] = False
            self.last_slot_pos[track_idx, valid] = kp[valid]
            self.last_slot_center[track_idx, valid] = det["center"]
            self.last_slot_frame_seen[track_idx, valid] = frame_idx
            self.tracker._update_object_local_side_template(self.object_local_side_template[track_idx], kp)

    def _track_prediction(self, track_idx: int, frame_idx: int) -> np.ndarray:
        gap = max(1, frame_idx - int(self.last_frame_seen[track_idx]))
        return self.tracker._predict_track_center(
            self.last_center[track_idx], self.last_velocity[track_idx], gap
        )

    def _park_track(
        self, track_idx: int, peer_idx: int, frame_idx: int, reason: str, distance_px: float
    ) -> None:
        if track_idx < 0 or track_idx >= self.n_tracks or bool(self.parked[track_idx]):
            return
        if not bool(self.initialized[track_idx]) or not self.tracker._valid_xy(self.last_center[track_idx]):
            return
        axis = np.array([0.0, 0.0], dtype=np.float32)
        if 0 <= peer_idx < self.n_tracks and self.tracker._valid_xy(self.last_center[peer_idx]):
            axis = self.tracker._unit_vector(self.last_center[track_idx] - self.last_center[peer_idx])
        if float(np.linalg.norm(axis)) < 1e-6:
            axis = self.tracker._unit_vector(self.last_velocity[track_idx])
        seed = self.tracker._track_seed_point(
            track_idx, self.groups[track_idx], self.last_slot_pos, self.last_center
        )
        self.parked[track_idx] = True
        self.parked_peer[track_idx] = int(peer_idx)
        self.parked_axis[track_idx] = axis
        self.parked_seed_frame[track_idx] = max(0, int(self.last_frame_seen[track_idx]))
        self.parked_seed_point[track_idx] = seed
        self.tracker._multiobject_stat("event_occlusion_tracks_parked")
        self.tracker._record_occlusion_memory_event(
            "event_occlusion_park",
            frame_idx,
            track=track_idx,
            peer=int(peer_idx),
            reason=str(reason),
            distance_px=float(distance_px),
            seed_frame=int(self.parked_seed_frame[track_idx]),
            seed_point=seed,
            axis=axis,
        )

    def _unpark(self, track_idx: int) -> None:
        self.parked[track_idx] = False
        self.parked_peer[track_idx] = -1
        self.parked_axis[track_idx] = 0.0
        self.parked_seed_frame[track_idx] = -1
        self.parked_seed_point[track_idx] = np.nan

    def _expire_stale_parked(self, frame_idx: int) -> None:
        max_gap = max(1, int(getattr(self.tracker, "event_occlusion_reacquire_max_gap", 420)))
        for track_idx in np.flatnonzero(self.initialized & self.parked).tolist():
            gap = frame_idx - int(self.last_frame_seen[track_idx])
            if gap <= max_gap:
                continue
            self.tracker._multiobject_stat("event_occlusion_memory_expired")
            self.tracker._record_occlusion_memory_event(
                "event_occlusion_memory_expired",
                frame_idx,
                track=track_idx,
                gap=int(gap),
                seed_frame=int(self.parked_seed_frame[track_idx]),
                seed_point=self.parked_seed_point[track_idx],
            )
            self._expire_track(track_idx)

    def _expire_stale_lost(self, frame_idx: int) -> None:
        if not bool(getattr(self.tracker, "lost_track_reacquire_enabled", True)):
            return
        max_gap = max(1, int(getattr(self.tracker, "lost_track_reacquire_max_gap", 420)))
        for track_idx in np.flatnonzero(self.initialized & ~self.parked).tolist():
            if int(self.last_frame_seen[track_idx]) < 0:
                continue
            gap = frame_idx - int(self.last_frame_seen[track_idx])
            if gap <= max_gap:
                continue
            self.tracker._multiobject_stat("lost_track_memory_expired")
            self.tracker._record_occlusion_memory_event(
                "lost_track_memory_expired",
                frame_idx,
                track=track_idx,
                gap=int(gap),
            )
            self._expire_track(track_idx)

    def _expire_track(self, track_idx: int) -> None:
        """A future occupant of this slot must start without the previous animal's pose."""
        self._unpark(track_idx)
        self.initialized[track_idx] = False
        self.last_center[track_idx] = np.nan
        self.last_velocity[track_idx] = 0.0
        self.last_slot_pos[track_idx] = np.nan
        self.last_slot_center[track_idx] = np.nan
        self.object_local_side_template[track_idx] = np.nan
        self.last_slot_frame_seen[track_idx] = -1
        self.last_frame_seen[track_idx] = -1
        self.last_score[track_idx] = 0.0
        self.far_candidates.pop(track_idx, None)

    def _apply_anchors(
        self, frame_idx: int, anchor_frame: np.ndarray, anchor_object_boxes_frame: np.ndarray | None
    ) -> None:
        anchors: list[_PoseObservation] = []
        for group_idx, group in enumerate(self.groups):
            pts = anchor_frame[group, :].astype(np.float32, copy=False)
            valid = ~np.isnan(pts).any(axis=1)
            center, _ = self.tracker._object_box_center_size_for_group(anchor_object_boxes_frame, group_idx)
            if np.isnan(center).any():
                if not np.any(valid):
                    continue
                center = self.tracker._target_center_for_anchor_group(anchor_frame, group_idx, group)
                box = None
            else:
                box = anchor_object_boxes_frame[group_idx]
            anchors.append(_PoseObservation(pts, valid, center.astype(np.float32), object_bbox=box))

        if anchors:
            for track_idx, row in self._match_anchors(anchors).items():
                self._write_anchor(frame_idx, track_idx, anchors[row])

    def _match_anchors(self, anchors: list[_PoseObservation]) -> dict[int, int]:
        """Match active tracks by predicted center, then use free tracks for unmatched anchors."""
        mapping: dict[int, int] = {}
        active = np.flatnonzero(self.initialized)
        if active.size:
            cost = np.full((len(active), len(anchors)), 1e9, dtype=np.float64)
            for row, track_idx in enumerate(active):
                pred = self.last_center[track_idx] + self.last_velocity[track_idx]
                if np.isnan(pred).any():
                    continue
                for col, anchor in enumerate(anchors):
                    cost[row, col] = float(np.linalg.norm(pred - anchor.center))
            for row, col in self.tracker._linear_assignment(cost):
                if cost[row, col] < 1e9:
                    mapping[int(active[row])] = int(col)

        used = set(mapping.values())
        free_rows = (i for i in range(len(anchors)) if i not in used)
        for track_idx, row in zip(np.flatnonzero(~self.initialized), free_rows, strict=False):
            mapping[int(track_idx)] = row
        return mapping

    def _write_anchor(self, frame_idx: int, track_idx: int, anchor: _PoseObservation) -> None:
        group = self.groups[track_idx]
        pts = anchor.keypoints
        valid = anchor.valid
        pairs: list[tuple[int, int]] = []
        if np.any(valid):
            slot_valid = ~np.isnan(self.last_slot_pos[track_idx]).any(axis=1)
            if not getattr(self.tracker, "keypoint_order_fixed", True) and np.any(slot_valid):
                _, pairs = self.tracker._match_keypoints_for_overwrite(self.last_slot_pos[track_idx], pts)
            elif getattr(self.tracker, "_unordered_keypoint_groups", []) and np.any(slot_valid):
                pairs = self.tracker._overwrite_pairs_with_unordered_groups(
                    self.last_slot_pos[track_idx],
                    pts,
                    valid,
                )
            if not pairs:
                pairs = [(local_idx, local_idx) for local_idx in range(min(len(group), pts.shape[0]))]

        for local_track, local_anchor in pairs:
            if local_track >= len(group) or local_anchor >= pts.shape[0] or not valid[local_anchor]:
                continue
            label_idx = group[int(local_track)]
            self.coords[frame_idx, label_idx] = pts[int(local_anchor)]
            self.conf[frame_idx, label_idx] = 1.0
            self.last_slot_pos[track_idx, int(local_track)] = pts[int(local_anchor)]
            self.last_slot_frame_seen[track_idx, int(local_track)] = frame_idx

        written = ~np.isnan(self.coords[frame_idx, group, :]).any(axis=1)
        center = (
            anchor.center
            if anchor.object_bbox is not None
            else self.tracker._target_center_for_anchor_group(self.coords[frame_idx], track_idx, group)
        )
        if not np.isnan(center).any():
            self.last_center[track_idx] = center.astype(np.float32)
        elif np.any(written):
            self.last_center[track_idx] = (
                self.coords[frame_idx, group, :][written].mean(axis=0).astype(np.float32)
            )
        else:
            self.last_center[track_idx] = anchor.center
        updated = self.last_slot_frame_seen[track_idx] == frame_idx
        self.last_slot_center[track_idx, updated] = self.last_center[track_idx]
        self.last_velocity[track_idx] = 0.0
        self.last_frame_seen[track_idx] = frame_idx
        self.initialized[track_idx] = True
        # A partial or unordered annotation may belong to a different track index.
        self._unpark(track_idx)
