# Tracking landmarks across frames

An animal's identity and a landmark's identity are separate questions. A
detector locates each animal. The pose model estimates landmarks within each
crop. The linker associates animals across frames. Within each animal,
BehaveAgent can also associate interchangeable landmarks, such as a pair of
ears, over time.

## Define which landmarks may exchange places

Use fixed labels for landmarks with distinct meanings. If either ear can be
annotated first, give both a common `unordered_group` in the tracking schema.
For example, a single animal's keypoint list might contain the following entries.

```json
[
  {"name": "nose"},
  {"name": "ear_a", "unordered_group": "ears"},
  {"name": "ear_b", "unordered_group": "ears"},
  {"name": "body_center"},
  {"name": "tail_base"}
]
```

Only the two ears can exchange assignments. The nose, body center and tail base
each have their own target. Repeat the same landmark names and group membership
for other instances of the same object type. Give other interchangeable pairs
their own group names. Grouping a foreleg with a hindleg would allow the model
to exchange their meanings during training.

For direct Python calls, `BehaveAgentPoseTracker.track` accepts the keyword
`unordered_keypoint_groups=[[1, 2]]` for the example above. Indices are
zero-based and local to one animal. Groups must be disjoint and each must
have at least two distinct members. The following rules cover the default
fixed-order training configuration.

| Input to the tracker | Training behavior |
| --- | --- |
| One or more declared groups | Match targets only within each declared group. |
| `None` or omitted | Check compatible landmark names against the annotated geometry. |
| `[]` in a direct Python call | Keep every landmark fixed. |

An app review bundle with no group declarations requests automatic detection.
For a strictly ordered experiment, set
`BEHAVEAGENT_POSE_UNORDERED_AUTODISCOVER=0` before starting the app and
omit group declarations. Inspect `unordered_keypoint_groups.active` and
`rejected` in the pose summary to see the actual decision.

Automatic detection requires a compatible name pair in each instance and
at least eight usable anchor poses. It checks for approximate mirror symmetry
about a candidate body axis. The default threshold is 70% of usable poses.
Changing camera angle, occlusion or inconsistent labels can defeat this test.
A bare numerical suffix can also refer to a distinct segment. Declare groups
when you know the correspondence.

### Reopening a model trained with incompatible pairs

If the names in a saved model show that a grouped pair consists of different
landmarks, the preview and tracking summary report a warning. The model still
opens and the tracker skips the unverified grouping. The weights can retain the original confusion.
Train a fresh model with confirmed groups and the original annotations
before relying on those positions. Check the saved output under
`landmark_warning` and the affected group's
`unordered_state_restore.ignored_saved_groups`. A model with incomplete
metadata can lack enough evidence to issue a warning.

### Keeping reviewed anchors

After review, the accepted points are the starting set for refinement. Each
subsequent round adds its accepted positions to the cumulative file. For
multiple tracking groups, the saved file follows the merged label order.
Saving a model copies the effective training coordinates into its bundle.

For a request with several models, BehaveAgent keeps each model's detector,
crop weights, masks and landmark groups together through review. Group
indices refer to one animal. For example, the same two wing indices apply
to each fly in a shared model. If training fails for one group, completing a
later round with the remaining groups leaves the result marked incomplete.
Check `group_completion.missing_labels` before analyzing a partial result.

The library also keeps the per-pair distance thresholds learned from the
training anchors. The tracker uses them to flag two landmarks that are
implausibly close. With no matching calibration, that check is
unavailable. Inspect `duplicate_keypoint_guard` in the group diagnostics.

The loader accepts final weights, training epochs containing
`model_state_dict`, and wrapped `state_dict` files. Fine-tuning initializes
compatible tensors from the selected model. It starts a new optimizer and
training schedule.

## Interpret the tracks

During training, each prediction can match at most one visible target.
The structural loss pools distances across interchangeable labels and shares
the weight of a connection across its equivalent landmark pairs. A different
annotation order therefore supplies the same geometric constraint.

At inference, a single peak cannot supply both members of a pair. Motion,
the animal's orientation when available and recent observations guide the
assignment. A brief gap can be repaired from neighboring observations or
supported geometry. To estimate a missing fixed landmark, the tracker first
aligns a previously annotated pose using fixed points and the centroids of
complete groups. When individual members can be paired without relying on
their names, it refines the alignment using their positions, giving more
weight to nearby points. Geometry can supply one missing member of an
interchangeable group only when every other member has a unique match.

A sudden reversal of the reference axis can be a real turn or a detection
error. For consecutive frames with two well-separated observations, the
tracker compares the motion of the pair with the rotation and scale inferred
from the axis. It allows for ordinary variation in pair spacing. Independent
fixed landmarks can help distinguish a turn from two misplaced reference
points. Missing, repaired and low-confidence points cannot supply this
additional evidence. A real half-turn between sampled frames can still be
ambiguous, especially when other landmarks disappear.

If the reference axis is short, a small error in its length can imply a
large movement elsewhere. The tracker also fits rotation, zoom and
translation to the fixed landmarks and the midpoint of the pair. To support
a turn, this fit must predict both members and the observed fixed points
within a quarter of the pair spacing. At least one other fixed point must
move far enough to distinguish rotation from translation with zoom.

When motion unambiguously links both members, a change of reference can
reverse their apparent sides. Accumulating those conflicting observations
could force an exchange at a much earlier gap. The tracker aligns
orientation evidence along each continuous path.
A shift that persists past the end of the path needs at least two
consistent observations on each side and one abrupt heading change.
A second jump or an unobserved heading in either neighboring path can
signal a hidden return, so the original costs apply in those cases.
The original disagreement still counts toward `ambiguous_frames`. A lone
member cannot lock the assignment. A hidden turn or a misplaced reference
at the edge of a gap can still lead to a switch.

When reusing a model, the tracker checks motion before assigning the
anonymous channels. It compares a point with every position in that
animal's last complete set and seeks the largest one-to-one match within
the motion limit. Two points cannot both rely on a single previous location.
A partial set stays in the output without replacing the reference.
Missing, zero-confidence or coincident members do not form a complete set.
There is no set-based rejection before the first complete observation or
after the motion history expires. A spurious detection inside a reachable
region can still pass. Fixed landmarks retain their individual limits.
The raw export keeps the requested channel order.

When secondary heatmap peaks are enabled, a backup must also reach a
distinct prior. Two channels can have the same top peak and confidence,
yet offer different alternatives. In that case the tracker uses the
reachable alternatives to give the solver a repeatable input order.
The motion limit and the cost of each possible match stay the same.

When two candidate peaks are too close to keep separately, the stronger
one survives. A direct observation takes priority over a repair. For an
exact score tie, the tracker compares image x and then y so that exchanging
anonymous channels cannot decide which position survives. This convention
provides no evidence about side or accuracy. Competing interpolations can
both be wrong. Exclude repaired positions when direct evidence is required.

A second kind of tie occurs when two paths have the same cost, for example
after a long disappearance. The tracker indexes measured positions by image
coordinates to break the tie, preserving the initial naming convention.
This leaves the evidence for each path unchanged. An equally plausible
assignment after a gap can still correspond to a different physical point.

Each anonymous label follows a trajectory within the video. An `a` label
does not establish anatomical left, and the same letter in two recordings
need not refer to the same side. An unobserved crossing and a reversal can
produce identical evidence. Review uncertain encounters against the
original video before using a side-specific measure.

Use the recorded coordinate labels. Source names, display aliases and the
order in a saved model can differ. When a compatible model is reused,
coordinates, confidence and repair flags follow the requested label order.

### Interpreting multi-animal encounters

The linker uses predicted motion to assign detections to tracks. It rules
out unreachable matches before solving the assignment. When tracks approach
one shared detection, the nearest track can continue and competitors may
pause. Recovery requires a distinct position and sufficient separation
from alternative matches. Once a track expires, a new occupant starts
without the previous occupant's pose history.

A track number is therefore a local estimate of identity. After a long
occlusion, a track can restart on a different animal. Review source frames
at close encounters, gaps and restarts before treating individual outcomes
as longitudinal measurements. A model trained with anonymous landmark
groups still follows these animal-level rules.

## Separate repairs from direct observations

In the analysis REPL, choose a dataset ID from `list_tracking_datasets()`.
The optional mask is a boolean array with one entry per frame and landmark.
A true entry marks a missing point or a point repaired during tracking.
The mask describes the tracking stage. Later filtering does not update it.

```python
import numpy as np

data = load_tracking_dataset(dataset_id, include_interpolated_mask=True)
xy = data["coords_3d"]
finite = np.isfinite(xy).all(axis=-1)
mask = data["interpolated_mask"]
if mask is None:
    print("Repair status unavailable for this dataset")
else:
    direct = finite & ~mask
    repaired = finite & mask
    missing = ~finite
    for i, label in enumerate(data["labels"]):
        print(label, direct[:, i].sum(), repaired[:, i].sum(), missing[:, i].sum())
```

The loader returns `None` when no mask is available, including when a merged
group lacks the information. Confidence is a model
score. A high score alone cannot establish a correct side or identity.

## Compare versions

Archive the model weights, training annotations, original video, tracking
summary and software revision together. Rerunning a saved model tests changes
to inference. A new training objective only takes effect after retraining.
For an unordered pair, report location error after one-to-one matching,
the fraction with both landmarks observed, and temporal identity errors
where independent labels exist. Report fixed landmarks separately. A lower
switch count can reflect more missing points, so always inspect coverage.

### Repeat a training run

Grouping applies to the detector's landmark offsets and visibility, as well as
to the crop model. Refit both stages after correcting a grouping error. Keep
the train and validation images, label order, frame order, batch sizes and
checkpoint rule fixed. Save the assigned groups and selected epoch of each
stage. Check the number of completed optimizer updates in the iteration
history. A seed by itself can still give different updates on CUDA.

For a controlled comparison in a dedicated Python process, set
`CUBLAS_WORKSPACE_CONFIG=:4096:8` in the environment before starting Python.
Initialize the following settings in the training script before building a
tracker or loading the data.

```python
import random

import numpy as np
import torch

seed = 13
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
```

These settings affect the whole Python process. A deterministic run may
stop if an operation lacks a suitable implementation. Check repeatability
on your own GPU and software versions. Compare the inputs and model tensors
after the first few updates in two fresh processes. Keep the original
checkpoint when you need the same fitted weights.
