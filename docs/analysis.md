# Reviewing an analysis

## From frames to measurements

Define what the animal and each landmark mean before asking the agent to
produce a group statistic. For a center-occupancy analysis, for example, record
the arena boundary, how the center is defined, which point represents the
animal, and how to handle occlusions. Specify the experimental unit and any
repeated measures.

1. **Check the inputs.** Confirm the active file, video frame rate, spatial
   calibration, subject identifiers, conditions and time range.
2. **Inspect the anchors.** Review sparse annotations on frames with varied
   poses and lighting. In the CLI use `/reviews`, `/review open ID` and
   `/approve ID`, or `/reject ID` to cancel the continuation. A graphical
   display is needed to open a detached editor.
3. **Inspect the tracks.** Look for identity swaps, coordinate jumps, failures
   close to walls and gaps during occlusion. Check overlays on frames that
   were not selected for training. Check which tracks were interpolated and
   how much of the video has valid detections. A final track must have at
   least one complete x/y observation. Empty runs retain diagnostics.
4. **Audit the estimate.** Ask for per-animal summaries with the denominator,
   units, missingness, exclusions and variability. Check whether a failed
   tracking group or an unknown recording duration could change the result.
   Several frames of the same animal do not establish independent replication.
5. **Save the evidence.** Retain the inputs, corrected anchors, model bundle,
   analysis code and results together with the software revision.

A grouped run can preserve successful tracks when another group fails.
The result is marked incomplete and cannot be registered as a complete model.
Resolve missing groups before drawing conclusions about those subjects.

## Selecting tracking data

In the analysis REPL, inspect `list_tracking_datasets()` and select the
reported dataset ID. Use `load_tracking_dataset(dataset_id)` to read the
coordinates, label order, confidence and frame rate. The `coords_3d` array
has shape `(frames, labels, 2)`. A video can have several datasets. If a
selection is ambiguous, supply an ID. If an accepted coordinate file is
missing, restore it or explicitly accept a replacement before repeating
the measurement.

Pass `include_interpolated_mask=True` to `load_tracking_dataset` to distinguish
direct observations from repaired and missing points. See the
[pose tracking guide](pose-tracking.md) for an example and the conventions
for unordered landmark pairs.

Use the recorded paths when writing analysis scripts. For tracks with more
than two labels, the filename includes a short hash of the ordered labels. Separate groups can start with the same two names. The hash
keeps those files distinct from one another and from the combined track.

## Reuse and fine-tuning

Use `/tracking-models list` and `/tracking-models show MODEL_ID` to inspect
available models. The agent can ask in chat whether to reuse, fine-tune or
train a fresh model. Check whether camera position, labels, scale and subject
appearance are compatible. New registrations compare detector and crop
checkpoint contents across training groups. Retraining at the same path can
therefore create a separate bundle without overwriting the saved copy.

By default fine-tuning pools anchors from up to 20 earlier videos in the parent
lineage and aligns columns by label. Missing sources or unmatched labels can
reduce that set. Matching parameters initialize the detector and crop-pose
model. Use `/settings get KEY` to inspect the active behavior.

| Setting | Meaning |
| --- | --- |
| `tracking/fine_tune_pool_lineage_anchors` | Include prior training anchors. |
| `tracking/fine_tune_max_lineage_videos` | Bound the number of earlier videos. |
| `tracking/fine_tune_warm_start_crop_pose` | Initialize the crop model from compatible parent weights. |
| `review/policy` | `ask` requests user decisions. `autonomous` delegates eligible decisions to the agent. |
| `skills/auto_enable_drafts` | Automatically enable drafted skills and protocols. The default is off. |

If you reserve a video for validation, check the complete model lineage for
overlap with training. Inspect the learning ledger in long-term memory for
model, definition and skill decisions.

## Discovery

A coordinator schedules analyses in isolated workers. Each run records plans,
definitions, evidence and unresolved work. Start with a concrete question and
a small profile. A higher concurrency setting can increase provider and GPU
usage. In the terminal, use a prepared experiment with a configured model.

```bash
./behaveagent --experiment demo \
  --discovery-once "How consistent is center occupancy within each animal?" \
  --discovery-profile medium --discovery-parallel 1 \
  --discovery-validation exploratory --discovery-fresh
```

- **Validation** defaults to `exploratory`. `strict` also requires the planned
  robustness and alternative-explanation checks. Both policies require
  attention to measurement quality, uncertainty and multiple comparisons.
  An inconclusive result can still be a completed analysis.
- **History** starts fresh by default. `--discovery-dataset-memory` allows
  prior directions, definitions, findings and model accounts to inform a new
  run. Reusing the same observations remains exploratory even with fresh
  history or stricter checks.
- **Recovery** uses the original saved run directory. Resuming preserves
  frozen protocols and validation policy. The experiment lock prevents
  multiple coordinators from writing the same run.

```bash
./behaveagent --experiment demo --discovery-once \
  --discovery-resume "conversation_histories/demo/long_term_memory/discovery/RUN_ID"
```

Replace `RUN_ID` with the existing directory name. If a lock is held, check the
running job and workers before trying again. Review `final_report.md` when
available. Look for blocked tasks, unmet evidence requirements and checks
that could not run. Treat technical checks as information about the analysis
pipeline. A retrospective explanation has less predictive weight than a
prediction recorded against a fixed protocol before an analysis.

## What to preserve

| Location | Contents |
| --- | --- |
| `conversation_histories/ID/videos/` and `data/` | Imported inputs and media. |
| `conversation_histories/ID/autosave.json` | Conversation and session state. |
| `conversation_histories/ID/long_term_memory/` | Artifact ledger, coordinates, masks, reviews, discovery runs and other durable results. |
| `conversation_histories/ID/logs/` | Python execution logs, run metrics and traces. |
| `model_library/`, `skills/`, `protocols/` and `operational_definition_library/` | Shared resources referenced by experiments. |

These are the default locations. Include any custom paths or external source
files in your own backup. Store credentials separately. Traces can contain
prompts, frames, paths and provider output. Redacting recent code in model
context with `context/recent_repl_code_chars=0` does not delete local logs.

For a reproducible handoff, record `git rev-parse HEAD`, model IDs, checkpoint
SHA-256 hashes, runtime settings and training seeds. Review the registered
artifact paths and code, then repeat a small analysis from the saved inputs.
