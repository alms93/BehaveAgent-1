"""Temporal association of anonymous landmarks in image and object coordinates."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def _length(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points, axis=-1)


def fit_axis(
    poses: np.ndarray,
    pair: tuple[int, ...],
    fixed: list[int],
    preferred_center: int | None,
    min_samples: int,
    min_axis_px: float,
) -> dict | None:
    """Choose a rigid reference using separation, never annotation sidedness.

    An axis must be supported by observed fixed landmarks and resolve the
    projection of the pair consistently. Long but highly mobile axes often
    have poor lower-quartile separation.
    """
    if len(pair) != 2 or len(fixed) < 2:
        return None
    poses = poses[np.isfinite(poses[:, pair]).all(axis=(1, 2))]
    if len(poses) < min_samples:
        return None
    if len(poses) > 2048:
        poses = poses[np.linspace(0, len(poses) - 1, 2048, dtype=int)]
    delta = poses[:, pair[1]] - poses[:, pair[0]]
    distances = _length(delta)
    mid = poses[:, pair].mean(axis=1)
    if preferred_center in fixed:
        options = [(preferred_center, k) for k in fixed if k != preferred_center]
    else:
        options = combinations(fixed, 2)
    best = None
    best_score = 0.0
    for center, ref in options:
        pivot = poses[:, center]
        axis = poses[:, ref] - pivot
        length = _length(axis)
        valid = np.isfinite(length) & (length > max(1e-6, min_axis_px)) & (distances > 1e-6)
        if valid.sum() < min_samples:
            continue
        unit = axis[valid] / length[valid, None]
        normal = np.column_stack((-unit[:, 1], unit[:, 0]))
        separation = np.abs((normal * delta[valid]).sum(axis=1))
        alignment = separation / distances[valid]
        typical = float(np.median(alignment))
        if typical < 0.7:
            continue
        offset = np.abs(((mid[valid] - pivot[valid]) * normal).sum(axis=1))
        length_median = float(np.median(length[valid]))
        # Prefer a reference close to the pair over a distant flexible extremity.
        proximity = np.minimum(_length(mid - pivot), _length(mid - poses[:, ref]))
        proximity = float(np.median(proximity[valid] / distances[valid]))
        quality = float(np.quantile(alignment, 0.25))
        score = quality * np.sqrt(valid.mean()) / (1 + 0.1 * proximity)
        if score <= best_score:
            continue
        best_score = score
        best = {
            "local_indices": list(pair),
            "center_index": center,
            "reference_index": ref,
            "source": "fixed_landmarks",
            "axis_samples": int(valid.sum()),
            "axis_length_p50_px": length_median,
            "side_scale_px": float(np.median(separation)) / 2,
            "axis_quality": quality,
            "straddles_axis": bool(np.median(offset / distances[valid]) < 0.25),
        }
    return best


def axis_minimum(axis: dict, floor: float) -> float:
    return max(1e-6, floor, 0.35 * float(axis.get("axis_length_p50_px", 0.0)))


def _position_order(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Order measured points for reproducible cost ties, leaving absent points last."""
    return np.lexsort((points[..., 1], points[..., 0], ~valid), axis=1)


def _two_state_path(same, exchange, preference):
    """Minimum-cost identity/swap path, including evidence after an occlusion."""
    count = len(preference)
    parents = np.zeros((count, 2), dtype=np.int8)
    keep, swap = 0.0, 0.0
    for t, (straight, cross, bias) in enumerate(zip(same, exchange, preference)):
        from_swap = swap + cross < keep + straight
        from_keep = keep + cross < swap + straight
        parents[t] = (from_swap, not from_keep)
        keep, swap = (
            (swap + cross if from_swap else keep + straight) - bias,
            (keep + cross if from_keep else swap + straight) + bias,
        )
    state = np.zeros(count, dtype=bool)
    state[-1] = swap < keep
    for t in range(count - 1, 0, -1):
        state[t - 1] = parents[t, int(state[t])]
    return state


def _relative_evidence(poses, confidence, pair, axis, minimum):
    """Estimate translation and relative side from fixed, visible landmarks."""
    origin = np.zeros((len(poses), 2), dtype=np.float32)
    side = np.zeros(len(poses), dtype=np.float32)
    if not axis:
        return origin, side
    i, j = axis["center_index"], axis["reference_index"]
    vector = poses[:, j] - poses[:, i]
    length = _length(vector)
    visible = np.isfinite(length) & (length >= axis_minimum(axis, minimum))
    quality = np.minimum(confidence[:, i], confidence[:, j])
    visible &= quality >= 0.25
    origin[:] = np.nan
    origin[visible] = poses[visible, i]
    normal = np.column_stack((-vector[:, 1], vector[:, 0])) / np.maximum(length[:, None], 1e-6)
    projection = np.sum((poses[:, pair] - origin[:, None]) * normal[:, None], axis=2)
    delta = poses[:, pair[0]] - poses[:, pair[1]]
    separation = _length(delta)
    both = visible & (separation > 0)
    side[both] = (projection[both, 0] - projection[both, 1]) / separation[both]
    if axis.get("straddles_axis"):
        scale = max(1e-6, axis["side_scale_px"])
        for k, sign in enumerate((1, -1)):
            single = visible & ~both & np.isfinite(projection[:, k])
            side[single] = 0.5 * sign * np.clip(projection[single, k] / scale, -1, 1)
    side *= np.clip((np.abs(side) - 0.2) / 0.6, 0, 1) * quality
    side *= float(axis.get("axis_quality", 1.0))
    return origin, side


def _pair_motion_limit(xy, span, indices, stable):
    """Compare motion in units of pair separation, allowing for camera zoom."""

    # Predict each member from its partner's translation. Either incoming
    # ordering is possible. A reversed reference alone cannot justify a swap.
    def direction(t):
        return (xy[t, 0] - xy[t, 1]) / span[t, None]

    a, b = direction(indices), direction(indices + 1)
    error = np.minimum(_length(a - b), _length(a + b))
    if stable.sum() >= 8:
        # Typical spacing changes provide an order-independent noise floor.
        # Use three robust standard deviations about zero (normal MAD scale).
        jitter = np.abs(np.diff(span)[stable]) / np.maximum(span[1:], span[:-1])[stable]
        error = np.maximum(error, 3 * 1.4826 * np.median(jitter))
    return error + 1e-6


def _rigid_rotation(xy, origin, heading, extra, indices, crossed):
    """Test rotation and zoom with a fit independent of the pair's order.

    The pivot, reference and pair midpoint are visible on these steps.
    Other landmarks only contribute when measured in both frames.
    """

    def frame(index):
        return np.concatenate(
            (
                origin[index, None],
                (origin[index] + heading[index])[:, None],
                xy[index].mean(axis=1, keepdims=True),
                extra[index],
            ),
            axis=1,
        )

    a, b = frame(indices), frame(indices + 1)
    valid = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    keep = valid[..., None]
    n = keep.sum(axis=1)
    center_a = np.where(keep, a, 0).sum(axis=1) / n
    center_b = np.where(keep, b, 0).sum(axis=1) / n
    u = np.where(keep, a - center_a[:, None], 0)
    v = np.where(keep, b - center_b[:, None], 0)
    # Least-squares complex multiplier on centered coordinates. The
    # reference axis has nonzero length, so the denominator is positive.
    denom = np.sum(u * u, axis=(1, 2))
    real = np.sum(u * v, axis=(1, 2)) / denom
    imag = np.sum(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], axis=1) / denom

    def prediction(points):
        x = points - center_a[:, None]
        rotated = np.stack((-x[..., 1], x[..., 0]), axis=-1)
        return center_b[:, None] + real[:, None, None] * x + imag[:, None, None] * rotated

    second = xy[indices + 1]
    # Test the alternative to the nearest continuation in image space.
    turned = np.where(crossed[indices, None, None], second, second[:, ::-1])
    scale = _length(second[:, 0] - second[:, 1])
    mismatch = _length(prediction(xy[indices]) - turned).max(axis=1)
    residual = np.where(valid, _length(prediction(a) - b), 0).max(axis=1)
    # Require an independent fixed landmark to distinguish a coherent turn
    # from a misplaced reference. A translating point provides no support.
    dist_a = a[:, 3:] - a[:, 2:3]
    dist_b = b[:, 3:] - b[:, 2:3]
    translation = _length(dist_a * np.hypot(real, imag)[:, None, None] - dist_b)
    independent = (valid[:, 3:] & (translation > 0.5 * scale[:, None])).any(axis=1)
    return independent & (real < 0) & (np.maximum(residual, mismatch) < 0.25 * scale)


def _supported_turns(xy, origin, heading, candidates, crossed, extra):
    """Allow a rapid turn only if it explains the motion of the observed pair."""
    alignment = np.sum(heading[:-1] * heading[1:], axis=1)
    indices = np.flatnonzero(candidates & (alignment < 0))
    if not len(indices):
        return indices

    def local(points, t):
        axis = heading[t]
        normal = np.column_stack((-axis[:, 1], axis[:, 0]))
        basis = np.stack((axis, normal), axis=-1)
        # Candidate headings are finite, visible and longer than the axis floor.
        relative = (points[t] - origin[t, None]) @ basis
        return relative / np.sum(axis**2, axis=1)[:, None, None]

    before = local(xy, indices)
    after = local(xy, indices + 1)
    # If the closest image assignment already crosses, test the straight one.
    alternate = np.where(crossed[indices, None, None], after, after[:, ::-1])
    width = np.minimum(_length(before[:, 0] - before[:, 1]), _length(after[:, 0] - after[:, 1]))
    error = _length(before - alternate).max(axis=1)

    span = _length(xy[:, 0] - xy[:, 1])
    limit = _pair_motion_limit(xy, span, indices, candidates & (alignment > 0))
    supported = error <= limit * width
    if extra is not None:
        # A half turn around the pair midpoint can leave both image positions
        # unchanged. Independent fixed landmarks can distinguish the two motions.
        def centered(t):
            return (extra[t] - xy[t].mean(axis=1, keepdims=True)) / span[t, None, None]

        rotating = _length(local(extra, indices) - local(extra, indices + 1)) / width[:, None]
        translating = _length(centered(indices) - centered(indices + 1))
        votes = (rotating < 0.5).sum(axis=1) - (translating < 0.5).sum(axis=1)
        supported = np.where(votes != 0, votes > 0, supported)
    allowed = (error < 0.5 * width) & supported
    if extra is not None:
        allowed |= _rigid_rotation(xy, origin, heading, extra, indices, crossed)
    return indices[allowed]


def _continuous_pair_steps(xy, score, steps, spacing, origin, heading, extra):
    """Choose unambiguous movements without assuming a fixed side in the image.

    After removing shared translation, a displacement below half the smaller
    separation identifies a unique neighbor. Keep both choices across gaps,
    foreshortening and fast turns supported by an intact reference axis.
    """
    vector = xy[:, 0] - xy[:, 1]
    width = _length(vector)
    earlier, later = vector[:-1], vector[1:]
    straight = _length(earlier - later)
    crossed = _length(earlier + later)
    reliable = (score.min(axis=1) >= 0.25) & (width >= 0.5 * spacing)
    unique = np.minimum(straight, crossed) < np.minimum(width[:-1], width[1:])
    connected = reliable[:-1] & reliable[1:] & (steps == 1) & unique
    turns = _supported_turns(xy, origin, heading, connected, crossed < straight, extra)
    connected[turns] = False
    return connected & (straight < crossed), connected & (crossed < straight)


def _align_reference(preference, reliable, straight, crossed, heading, frames):
    """Keep a later reference reversal from forcing a swap at an earlier gap.

    Motion fixes relative order within each connected path. Compare
    projections in that order so exchanging detector channels has no
    effect. Keep the original preference for ambiguity diagnostics.
    """
    segment = np.r_[0, np.cumsum(~(straight | crossed))][reliable]
    parity = np.r_[0, np.cumsum(crossed)][reliable] % 2
    orientation = (preference[reliable] < 0) ^ parity.astype(bool)
    boundary = np.diff(segment) != 0
    reversal = np.diff(orientation) & ~boundary
    if not reversal.any():
        return preference

    # A single reversed observation is insufficient. Check each end
    # separately when the path would leave a lasting change of orientation.
    first = np.r_[0, 1 + np.flatnonzero(boundary)]
    last = np.r_[first[1:] - 1, len(reliable) - 1]
    agree = orientation[first] == orientation[last]
    single_frame = np.r_[reversal, False][first] | np.r_[False, reversal][last]

    # A second heading reversal during or just across a gap may be the
    # return from a transient error. A lasting change requires a single
    # observed reversal inside this path, isolated from both neighbors.
    forward = np.sum(heading[1:] * heading[:-1], axis=1) > 0
    jumps = np.r_[0, np.cumsum(~forward)][frames[reliable]]
    start, end = jumps[first], jumps[last]
    quiet_before = start == np.r_[start[0], start[:-1]]
    quiet_after = end == np.r_[end[1:], end[-1]]
    isolated_turn = (end - start == 1) & quiet_before & quiet_after
    trusted = np.zeros(len(preference), dtype=bool)
    trusted[segment[first]] = agree | (isolated_turn & ~single_frame)

    # Correct whole runs of votes. A transient change and its return
    # cancel, leaving the reference beyond the path untouched.
    flip = np.zeros(len(preference), dtype=bool)
    flip[reliable[1:]] = reversal & trusted[segment[1:]]
    return np.where(np.cumsum(flip) % 2, -preference, preference)


def pair_path(
    poses: np.ndarray,
    confidence: np.ndarray,
    pair: tuple[int, int],
    spacing: float,
    axis: dict | None,
    axis_floor: float,
    side_weight: float,
    max_gap: int,
    fixed_indices: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve a pair across a video, retaining both candidates when order is uncertain.

    The first reliable observation defines an anonymous convention. Use
    confidence-weighted displacement relative to the pair or a pivot, with a soft
    orientation preference where the object axis is reliable. All distances
    are in units of the observed separation of this pair.
    """
    xy = poses[:, pair]
    score = confidence[:, pair]
    valid = np.isfinite(xy).all(axis=2) & (score > 0)
    frames = np.flatnonzero(valid.any(axis=1))
    swapped = np.zeros(len(poses), dtype=bool)
    uncertain = np.zeros_like(swapped)
    if len(frames) < 2:
        return swapped, uncertain
    origin, side = _relative_evidence(poses, confidence, pair, axis, axis_floor)
    xy, score, valid = xy[frames], score[frames], valid[frames]
    both = valid.all(axis=1)
    separation = _length(xy[:, 0] - xy[:, 1])
    if spacing <= 0:
        available = separation[both & (separation > 0)]
        if not len(available):
            # With no paired observation there is no evidence for two trajectories.
            uncertain[frames] = True
            return swapped, uncertain
        spacing = float(np.median(available))

    delta = np.diff(origin[frames], axis=0)
    delta[~np.isfinite(delta)] = 0
    # When both members are measured, their shared translation is known
    # without a pivot. Subtracting it before clipping costs keeps a rapid
    # camera pan from making both assignments look equally implausible.
    complete = both[:-1] & both[1:]
    movement = xy[1:][complete] - xy[:-1][complete]
    delta[complete] = movement.mean(axis=1)
    expected = xy[:-1] + delta[:, None]
    steps = np.diff(frames)
    memory = 1 / np.sqrt(steps)
    if max_gap > 0:
        memory[steps > max_gap] = 0

    def transition(order):
        shared = valid[:-1] & valid[1:, order]
        weights = np.sqrt(score[:-1] * score[1:, order]) * shared
        movement = _length(expected - xy[1:, order]) / spacing
        cost = np.where(shared, np.minimum(movement, 2.0), 0)
        # Missing one of two consecutive singletons gives a neutral match cost.
        support = shared.sum(axis=1)
        avg = np.sum(cost * weights, axis=1) / np.maximum(support, 1)
        neutral = 0.5 * np.sqrt(score[:-1].max(axis=1) * score[1:].max(axis=1))
        return np.r_[0.0, np.where(support, avg, neutral) * memory]

    same = transition([0, 1])
    exchange = transition([1, 0])
    evidence = side[frames] * np.where(both, score.min(axis=1), score.max(axis=1))
    reference = np.flatnonzero(both & (np.abs(evidence) >= 0.25))
    preference = np.zeros(len(frames))
    votes = preference
    if len(reference):
        preference = side_weight * evidence * np.sign(evidence[reference[0]])
        # A long run of reversed projections must not force an exchange during
        # uninterrupted motion. A missing pivot has no heading for this test.
        heading = poses[:, axis["reference_index"]] - origin
        others = [i for i in fixed_indices if i not in (axis["center_index"], axis["reference_index"])]
        extra = None
        if others:
            index = np.ix_(frames, others)
            extra = np.where((confidence[index] >= 0.25)[..., None], poses[index], np.nan)
        straight, crossed = _continuous_pair_steps(
            xy, score, steps, spacing, origin[frames], heading[frames], extra
        )
        exchange[1:][straight] = np.inf
        same[1:][crossed] = np.inf
        votes = _align_reference(preference, reference, straight, crossed, heading, frames)
    # At an exact tie (e.g. no motion memory after a gap), preferring
    # the incoming channel can reverse a whole stretch of the trajectory.
    # Reindex the two states without changing either path's cost. Keep
    # the original convention at the observation that set the reference.
    first = reference[0] if len(reference) else 0
    order = _position_order(xy, valid)[:, 0]
    reverse = order != order[first]
    changed = np.r_[False, reverse[1:] != reverse[:-1]]
    path = (
        _two_state_path(
            np.where(changed, exchange, same),
            np.where(changed, same, exchange),
            np.where(reverse, -votes, votes),
        )
        ^ reverse
    )
    if not preference.any() and path[0]:
        path = ~path
    swapped[frames] = path
    uncertain[frames[1:]] = (np.abs(same - exchange) + 2 * np.abs(preference))[1:] < 0.15
    # A conflict between a measured trajectory and a reliable reference
    # is worth reporting even when motion uniquely determined the path.
    uncertain[frames] |= (np.abs(evidence) >= 0.25) & (np.where(path, -preference, preference) < 0)
    return swapped, uncertain


def _match_after_partial_gap(distance, recent, assign):
    """Keep unambiguous neighbors before matching a returning group member."""
    if min(distance.shape) < 2 or not recent.any():
        return assign(distance)
    # A recent match must be at least twice as close as either alternative,
    # whichever side of the assignment we start from.
    row_limit = np.partition(distance, 1, axis=1)[:, 1]
    col_limit = np.partition(distance, 1, axis=0)[1]
    unique = 2 * distance < np.minimum(row_limit[:, None], col_limit[None, :])
    fixed = unique & recent
    if not fixed.any():
        return assign(distance)
    rows = np.flatnonzero(~fixed.any(axis=1))
    cols = np.flatnonzero(~fixed.any(axis=0))
    pairs = list(zip(*np.nonzero(fixed)))
    if len(rows) and len(cols):
        pairs.extend((rows[i], cols[j]) for i, j in assign(distance[np.ix_(rows, cols)]))
    return pairs


def multi_path(points, scores, max_gap, assign):
    """One-to-one tracking for groups with more than two anonymous members."""
    count, size = scores.shape
    permutations = np.tile(np.arange(size), (count, 1))
    visible = np.isfinite(points).all(axis=2) & (scores > 0)
    observed = visible.any(axis=1)
    if not observed.any():
        return permutations

    # An uninitialized slot or an exact matching tie must not use arbitrary
    # channel order. Map back to the first observation's names at the end.
    order = _position_order(points, visible)
    time = np.arange(count)[:, None]
    points = points[time, order]
    scores = scores[time, order]
    last = np.full((size, 2), np.nan, dtype=np.float32)
    seen = np.full(size, -1, dtype=int)
    velocity = np.zeros_like(last)
    for t, xy in enumerate(points):
        valid = np.isfinite(xy).all(axis=1) & (scores[t] > 0)
        current = np.flatnonzero(valid)
        if not len(current):
            continue
        age = t - seen
        known = np.flatnonzero((seen >= 0) & ((age <= max_gap) | (max_gap <= 0)))
        if len(known):
            forecast = last[known] + velocity[known] * np.minimum(age[known, None], 2)
            same_frame = np.ptp(seen[known]) == 0
            if same_frame and len(known) == len(current) == size:
                # A centroid estimates common motion only if both complete
                # groups were observed at a single time each.
                forecast += xy.mean(axis=0) - forecast.mean(axis=0)
            distance = _length(forecast[:, None] - xy[None, current])
            if same_frame:
                matches = assign(distance)
            else:
                adjacent = (age[known] == 1) & (scores[t - 1, permutations[t - 1, known]] >= 0.25)
                recent = adjacent[:, None] & (scores[t, current] >= 0.25)
                matches = _match_after_partial_gap(distance, recent, assign)
            choices = [(known[i], current[j]) for i, j in matches]
            taken = {k for k, _ in choices}
            used = {k for _, k in choices}
            spare = [i for i in range(size) if i not in taken]
            sources = [i for i in current if i not in used] + list(np.flatnonzero(~valid))
            for slot, source in choices + list(zip(spare, sources)):
                permutations[t, slot] = source
        source = permutations[t]
        update = valid[source]
        consecutive = update & (age == 1) & (seen >= 0)
        velocity[update] = 0
        velocity[consecutive] = (xy[source[consecutive]] - last[consecutive]) * (
            0.5 * scores[t, source[consecutive], None]
        )
        last[update] = xy[source[update]]
        seen[update] = t
    initial = order[np.argmax(observed)]
    assigned = order[time, permutations][:, np.argsort(initial)]
    assigned[~observed] = np.arange(size)
    return assigned
