"""Short-gap interpolation and pose reconstruction in model channel order."""

from __future__ import annotations

from itertools import combinations

import numpy as np


class PoseRefinementMixin:
    def _reject_fixed_collisions(
        self, points: np.ndarray, confidence: np.ndarray, groups: list[list[int]]
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Reject a brief collapse onto a different fixed landmark before smoothing.

        A collision alone is inconclusive in projection. Require clearly
        separated observations on both sides, an independent reference for
        object motion and evidence that only one point jumped. Never trade
        the semantic identities of the two channels.
        """
        limit = int(getattr(self, "refinement_temporal_max_gap", 12))
        enabled = bool(getattr(self, "refinement_enabled", True)) and limit > 0
        diag = {"enabled": enabled, "rejected_points": 0, "pairs": []}
        if not enabled or len(points) < 3:
            return points, confidence, diag
        unordered = {i for family in getattr(self, "_unordered_keypoint_groups", []) for i in family}
        bounds = getattr(self, "_duplicate_keypoint_guard_thresholds", {})
        reliable = np.isfinite(points).all(-1) & (confidence >= 0.25)
        rejected = np.zeros_like(reliable)
        for instance in groups:
            fixed = [i for i in range(len(instance)) if i not in unordered]
            if len(fixed) < 3:
                continue
            for a, b in combinations(fixed, 2):
                i, j = instance[a], instance[b]
                distance = np.linalg.norm(points[:, i] - points[:, j], axis=-1)
                both = reliable[:, i] & reliable[:, j]
                radius = bounds.get((a, b))
                if radius is None:
                    # Legacy model cards may predate distance calibration.
                    # Estimate a conservative lower scale from direct observations only.
                    sample = distance[both & (distance > 0)]
                    if len(sample) < 32:
                        continue
                    lower = np.clip(getattr(self, "duplicate_keypoint_guard_percentile", 5.0), 0, 50)
                    fraction = float(getattr(self, "duplicate_keypoint_guard_frac", 0.35))
                    radius = float(np.percentile(sample, lower)) * fraction
                if radius <= 0 or not np.isfinite(radius):
                    continue
                close = np.flatnonzero(both & (distance < radius))
                if not len(close):
                    continue
                apart = np.flatnonzero(both & (distance >= 2 * radius))
                refs = [instance[k] for k in fixed if k not in (a, b)]
                rejects = self._fixed_collision_outliers(
                    points, reliable, (i, j), refs, distance, close, apart, limit
                )
                if rejects:
                    frames, channels = zip(*rejects)
                    rejected[frames, channels] = True
                    diag["pairs"].append(
                        {
                            "indices": [i, j],
                            "radius_px": radius,
                            "source": "anchors" if (a, b) in bounds else "observed_spacing",
                            "rejected": [int(sum(ch == k for ch in channels)) for k in (i, j)],
                        }
                    )
        if rejected.any():
            points, confidence = points.copy(), confidence.copy()
            points[rejected], confidence[rejected] = np.nan, 0
            diag["rejected_points"] = int(rejected.sum())
        return points, confidence, diag

    @staticmethod
    def _fixed_collision_outliers(points, reliable, pair, refs, distance, close, apart, limit):
        """Find brief one-sided jumps, abstaining on crossings and gradual approaches."""
        insertion = np.searchsorted(apart, close)
        inside = (insertion > 0) & (insertion < len(apart))
        if not inside.any():
            return []
        rejected = []
        for t, k in zip(close[inside], insertion[inside]):
            left, right = apart[k - 1], apart[k]
            if right - left - 1 > limit:
                continue
            scale = min(distance[left], distance[right])
            active = np.asarray(refs)[reliable[[left, t, right]][:, refs].all(axis=0)]
            if not len(active):
                continue
            # A gradual movement into contact is plausible behavior, even if
            # the final points coincide. Require an abrupt collapse and return.
            region = slice(left + 1, right)
            measured = reliable[region, pair[0]] & reliable[region, pair[1]]
            if np.any(distance[region][measured] > 0.25 * scale):
                continue
            positions = points[[left, t, right]]
            origin = np.median(positions[:, active], axis=1)
            relative = positions[:, pair] - origin[:, None]
            if np.any(np.linalg.norm(relative[2] - relative[0], axis=-1) > 0.35 * scale):
                continue
            step = np.linalg.norm(relative[[0, 2]] - relative[1], axis=-1)
            for slot in (0, 1):
                if step[:, slot].min() > 0.65 * scale and step[:, 1 - slot].max() < 0.25 * scale:
                    rejected.append((t, pair[slot]))
        return rejected

    @staticmethod
    def _similarity_transform_2d(
        src: np.ndarray,
        dst: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Fit a proper rotation, translation and scale with optional normalized weights."""
        dtype = np.float32 if weights is None else np.float64
        src = np.asarray(src, dtype=dtype)
        dst = np.asarray(dst, dtype=dtype)
        if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[0] < 2 or src.shape[1] != 2:
            return None
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            return None
        src_mean = src.mean(axis=0) if weights is None else weights @ src
        dst_mean = dst.mean(axis=0) if weights is None else weights @ dst
        src0 = src - src_mean
        dst0 = dst - dst_mean
        weighted = src0 if weights is None else weights[:, None] * src0
        src_var = float(np.sum(weighted * src0))
        if not np.isfinite(src_var) or src_var < 1e-6:
            return None
        cov = (weighted.T @ dst0) / float(src.shape[0])
        try:
            u, _, vt = np.linalg.svd(cov.astype(np.float64), full_matrices=False)
        except np.linalg.LinAlgError:
            return None
        rot = (u @ vt).astype(dtype)
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = (u @ vt).astype(dtype)
        scale = float(np.sum((weighted @ rot) * dst0) / max(src_var, 1e-6))
        if not np.isfinite(scale) or scale <= 0.0:
            return None
        trans = dst_mean - scale * (src_mean @ rot)
        return rot, trans, scale

    @staticmethod
    def _bad_runs(mask: np.ndarray) -> list[tuple[int, int]]:
        bad = np.asarray(mask, dtype=bool)
        runs: list[tuple[int, int]] = []
        start: int | None = None
        for idx, value in enumerate(bad):
            if bool(value) and start is None:
                start = int(idx)
            elif not bool(value) and start is not None:
                runs.append((start, int(idx - 1)))
                start = None
        if start is not None:
            runs.append((start, int(len(bad) - 1)))
        return runs

    def _refine_pose_tracks(
        self,
        coords: np.ndarray,
        confidence: np.ndarray,
        anchor_coords: np.ndarray,
        groups: list[list[int]],
        label_order: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        enabled = bool(getattr(self, "refinement_enabled", True))
        refined = np.asarray(coords, dtype=np.float32).copy()
        refined_conf = np.asarray(confidence, dtype=np.float32).copy()
        flags = np.zeros(refined_conf.shape, dtype=np.uint8)
        diag = {
            "enabled": enabled,
            "temporal_max_gap": int(getattr(self, "refinement_temporal_max_gap", 12)),
            "geometry_max_gap": int(getattr(self, "refinement_geometry_max_gap", 18)),
            "geometry_min_context": int(getattr(self, "refinement_geometry_min_context", 2)),
            "geometry_max_residual_frac": float(getattr(self, "refinement_geometry_max_residual_frac", 0.10)),
            "geometry_max_residual_floor_px": float(
                getattr(self, "refinement_geometry_max_residual_floor_px", 8.0)
            ),
            "refinement_confidence": float(getattr(self, "refinement_confidence", 0.051)),
            "temporal_filled_points": 0,
            "geometry_filled_points": 0,
            "geometry_attempts": 0,
            "geometry_rejected_residual": 0,
            "per_feature": {},
            "flag_values": {"temporal": 1, "geometry": 2},
        }
        if not enabled:
            diag["reason"] = "disabled"
            return refined, refined_conf, flags, diag
        if refined.ndim != 3 or refined.shape[-1] != 2 or refined_conf.shape != refined.shape[:2]:
            diag["reason"] = "invalid_shapes"
            return refined, refined_conf, flags, diag

        n_frames, n_labels, _ = refined.shape
        threshold = float(getattr(self, "keypoint_min_confidence", 0.05))
        repair_conf = max(float(getattr(self, "refinement_confidence", 0.051)), threshold + 1e-4)
        temporal_max_gap = max(0, int(getattr(self, "refinement_temporal_max_gap", 12)))
        geometry_max_gap = max(0, int(getattr(self, "refinement_geometry_max_gap", 18)))
        max_step = max(1.0, float(self._keypoint_motion_gate_px(1)))

        observed = np.isfinite(refined).all(axis=2) & np.isfinite(refined_conf)
        observed &= (refined_conf >= threshold) & (refined_conf > 0)
        original_bad = ~observed
        for label_idx in range(n_labels):
            bad = original_bad[:, label_idx].copy()
            good = ~bad
            if int(np.sum(good)) < 2:
                continue
            for start, end in self._bad_runs(bad):
                gap = int(end - start + 1)
                if gap <= 0 or gap > temporal_max_gap:
                    continue
                left = start - 1
                right = end + 1
                if left < 0 or right >= n_frames or not good[left] or not good[right]:
                    continue
                step = float(
                    np.linalg.norm(refined[right, label_idx] - refined[left, label_idx]) / float(right - left)
                )
                if not np.isfinite(step) or step > max_step:
                    continue
                for frame_idx in range(start, end + 1):
                    alpha = (frame_idx - left) / float(right - left)
                    refined[frame_idx, label_idx] = (1.0 - alpha) * refined[
                        left, label_idx
                    ] + alpha * refined[right, label_idx]
                    refined_conf[frame_idx, label_idx] = repair_conf
                    flags[frame_idx, label_idx] |= np.uint8(1)

        if geometry_max_gap > 0 and groups and anchor_coords.ndim == 3:
            self._fill_pose_geometry(
                refined, refined_conf, flags, observed, anchor_coords, groups, repair_conf, diag
            )

        self._report_pose_repairs(diag, flags, label_order)
        return refined, refined_conf, flags, diag

    @staticmethod
    def _report_pose_repairs(diag: dict, flags: np.ndarray, label_order: list[str]) -> None:
        diag["temporal_filled_points"] = int(np.count_nonzero(flags & 1))
        diag["geometry_filled_points"] = int(np.count_nonzero(flags & 2))
        diag["per_feature"] = {}
        for idx, label in enumerate(label_order):
            label_flags = flags[:, idx]
            diag["per_feature"][str(label)] = {
                "temporal_filled": int(np.count_nonzero(label_flags & np.uint8(1))),
                "geometry_filled": int(np.count_nonzero(label_flags & np.uint8(2))),
                "refinement_rate": float(np.count_nonzero(label_flags) / max(len(flags), 1)),
            }

    def _fill_pose_geometry(self, points, confidence, flags, observed, anchors, groups, repair_conf, diag):
        """Fit from observations only. A repaired point cannot support another repair."""
        min_context = max(2, diag["geometry_min_context"])
        limit = max(
            diag["geometry_max_residual_floor_px"],
            float(getattr(self, "_default_crop_side", 96.0)) * diag["geometry_max_residual_frac"],
        )
        unordered = getattr(self, "_unordered_keypoint_groups", []) or []
        members = {i: tuple(indices) for indices in unordered for i in indices}
        for group in groups:
            if len(group) <= min_context:
                continue
            samples = np.asarray(anchors[:, group], dtype=np.float32)
            samples = samples[np.isfinite(samples).all(axis=-1).sum(axis=1) > min_context]
            if not len(samples):
                continue
            # Only a complete unordered set has a comparable centroid in both poses.
            fixed = [i for i in range(len(group)) if i not in members]
            blocks = [[i] for i in fixed] + [list(indices) for indices in unordered]
            # Accumulate in double precision so relabeling larger groups does
            # not change a near-tie through float32 summation order.
            source = np.stack(
                [samples[:, block].mean(axis=1, dtype=np.float64) for block in blocks], axis=1
            ).astype(np.float32)
            for local, index in enumerate(group):
                bad = ~observed[:, index] & (flags[:, index] == 0)
                for start, end in self._bad_runs(bad):
                    if end - start + 1 > diag["geometry_max_gap"]:
                        continue
                    for frame in range(start, end + 1):
                        pose = points[frame, group]
                        visible = observed[frame, group]
                        context = [k for k, block in enumerate(blocks) if visible[block].all()]
                        if len(context) < min_context:
                            continue
                        target = np.stack(
                            [pose[blocks[k]].mean(axis=0, dtype=np.float64) for k in context]
                        ).astype(np.float32)
                        estimate = self._pose_from_support(
                            samples,
                            source[:, context],
                            [blocks[k] for k in context],
                            target,
                            pose,
                            visible,
                            local,
                            members.get(local),
                            min_context,
                            limit,
                            diag,
                        )
                        if estimate is None:
                            continue
                        points[frame, index] = estimate
                        confidence[frame, index] = repair_conf
                        flags[frame, index] |= np.uint8(2)

    @staticmethod
    def _match_visible_group(sample, observed, transform):
        """Find an order-independent correspondence, or keep only the centroid on a tie."""
        rot, trans, scale = transform
        ordered = sample[np.lexsort((sample[:, 1], sample[:, 0]))]
        predicted = scale * (ordered @ rot) + trans
        if len(ordered) == 2:
            # The sign of the dot product selects the lower squared-error bijection.
            axis = predicted[1] - predicted[0]
            other = observed[1] - observed[0]
            dot = float(axis @ other)
            if abs(dot) <= 1e-6 * np.linalg.norm(axis) * np.linalg.norm(other):
                return None
            return ordered, observed if dot > 0 else observed[::-1]
        distances = np.linalg.norm(predicted[:, None] - observed[None], axis=2)
        nearest = distances.argmin(axis=1)
        error = np.sort(distances, axis=1)
        if len(set(nearest)) < len(nearest) or np.any(error[:, 0] >= 0.8 * error[:, 1]):
            return None
        return ordered, observed[nearest]

    def _align_fixed_support(self, sample, pose, blocks, src, dst, transform, index):
        """Restore group shape once centroids have established a common frame."""
        x, y = [], []
        for block, a, b in zip(blocks, src, dst):
            matched = None
            if len(block) > 1:
                matched = self._match_visible_group(sample[block], pose[block], transform)
            if matched is None:
                x.append(a)
                y.append(b)
            else:
                x.extend(matched[0])
                y.extend(matched[1])
        if len(x) == len(src):
            return src, dst, transform

        src, dst = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        # Limit leverage from distant, flexible landmarks. The nearest positive
        # distance sets a length scale without depending on image resolution.
        distance = np.square(src - sample[index]).sum(axis=1)
        positive = distance[distance > 1e-6]
        weights = 1 / (distance + positive.min()) if len(positive) else np.ones(len(src))
        weights /= weights.sum()
        return src, dst, self._similarity_transform_2d(src, dst, weights)

    def _pose_from_support(
        self, samples, source, blocks, target, pose, visible, local, family, min_context, limit, diag
    ):
        """Resolve an anonymous missing member by elimination, never by its anchor slot."""
        if family is not None:
            siblings = [idx for idx in family if visible[idx]]
            if len(siblings) != len(family) - 1:
                return None
        candidates = []
        for sample, support in zip(samples, source):
            valid = np.isfinite(support).all(axis=1)
            if valid.sum() < min_context or not np.isfinite(sample[local]).all():
                continue
            if family is not None and not np.isfinite(sample[list(family)]).all():
                continue
            diag["geometry_attempts"] += 1
            src, dst = support[valid], target[valid]
            transform = self._similarity_transform_2d(src, dst)
            if transform is None:
                continue
            if family is None and any(len(block) > 1 for block in blocks):
                active = [block for block, ok in zip(blocks, valid) if ok]
                src, dst, transform = self._align_fixed_support(
                    sample, pose, active, src, dst, transform, local
                )
                if transform is None:
                    continue
            rot, trans, scale = transform
            # Rank every template on all the observed supports. Giving the closest
            # point more weight here would favor a spurious near-collision.
            residual = np.linalg.norm(scale * (src @ rot) + trans - dst, axis=1).mean()
            if residual > limit:
                continue
            if family is None:
                prediction = scale * (sample[local] @ rot) + trans
            else:
                projected = scale * (sample[list(family)] @ rot) + trans
                distances = np.linalg.norm(pose[siblings, None] - projected[None, :], axis=2)
                # An indistinguishable match gives no evidence about which member is absent.
                nearest = distances.argmin(axis=1)
                ordered = np.sort(distances, axis=1)
                if len(set(nearest)) < len(siblings) or np.any(ordered[:, 0] >= 0.8 * ordered[:, 1]):
                    continue
                if ordered[:, 0].max() > limit:
                    continue
                remaining = next(i for i in range(len(family)) if i not in nearest)
                prediction = projected[remaining]
                residual = max(residual, ordered[:, 0].mean())
            candidates.append((int(valid.sum()), float(residual), prediction))
        if not candidates:
            diag["geometry_rejected_residual"] += 1
            return None
        # Two reference points fit a similarity transform exactly. Prefer
        # well-supported matches and combine ties instead of taking the first anchor.
        support_count = max(n for n, _, _ in candidates)
        error = min(e for n, e, _ in candidates if n == support_count)
        best = [p for n, e, p in candidates if n == support_count and e <= error + 1e-4]
        prediction = np.median(best, axis=0)
        if np.median(np.linalg.norm(best - prediction, axis=1)) > limit:
            diag["geometry_rejected_residual"] += 1
            return None
        return prediction
