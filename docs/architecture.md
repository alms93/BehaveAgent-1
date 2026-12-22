# Following a measurement through BehaveAgent

Consider a request to measure how long an animal spends in the center of
an arena. A reviewer needs to identify the video, the landmark used for
position, the reviewed annotations, the coordinate series and the code that
turns those coordinates into a duration. This guide follows those records
through the application. See [Reviewing an analysis](analysis.md) for the
scientific checks at each step.

## 1. From a request to an experiment

The [launcher](../behaveagent) starts the [terminal](../behaveagent_cli/__main__.py)
or [desktop](../behaveagent_qt/main.py). Both use
[SessionRuntime](../core/session_runtime.py) to manage the active experiment,
conversation and saved state. A generation token protects the current session
from a late result after the user switches experiments.

- [Experiment data](../core/experiment_data.py) registers media and data
  files. [Artifact paths](../core/artifact_paths.py) defines their locations.
- [Agent runtime](../core/agent_runtime.py) runs a turn, starts Discovery
  or resumes a review. It returns a run outcome and emits events to the
  interface. The desktop runs this work in a [worker](../behaveagent_qt/workers/graph_worker.py).
- In graph mode, [graph.py](../graph.py) prepares messages, invokes the
  selected model, executes tools and merges their results. [Codex sessions](../core/codex_runtime.py)
  have a separate execution path. Shared settings live in
  [runtime_settings.py](../core/runtime_settings.py).

Read the [tool registry](../tools/registry.py) for the available tools.
The callable descriptions and argument types are part of the model
interface. To read the prompts and tool descriptions in one place,
[export them](development.md#exporting-the-prompts).

## 2. From a video to reviewed anchors

Start at `track_behavior_features` in [interactive_tools.py](../interactive_tools.py).
The wrapper resolves the selected videos and decides whether to use an
existing model, prepare annotations or continue a review. Most of the work
is in [tools/interactive](../tools/interactive/).

| Question | Code to inspect |
| --- | --- |
| Which landmarks belong to each object and training group? | [Tracking schema](../core/tracking_schema.py) and [shared tracking](../tools/interactive/shared_tracking.py) |
| Which model and training history apply? | [Model decisions](../tools/interactive/model_decisions.py), [reuse](../tools/interactive/model_reuse.py) and [model library](../tools/interactive/tracking_model_library.py) |
| Where did the example points come from? | [Sparse grounding](../tools/interactive/sparse_grounding.py), [PaintPoint](../tools/interactive/paintpoint_grounder.py) and its [prompt, montage and decoding steps](../tools/interactive/_paintpoint/) |
| Which frames went to review? | [Anchor preparation](../tools/interactive/anchor_preparation.py) and [saved anchors](../tools/interactive/saved_anchors.py) |
| How do corrections reach the pending run? | [Review queue](../core/review_queue.py), [review editor](../behaveagent_qt/review_editor.py) and [tracking continuation](../tools/interactive/tracking_review.py) |

The pending review and the result of resuming it are distinct records.
When investigating an interrupted review, check the saved request, queue
entry and session commit together. Interface logic lives in
[desktop reviews](../behaveagent_qt/reviews.py) and [CLI reviews](../behaveagent_cli/reviews.py).

## 3. From annotations to tracks and masks

[GroundingTracking](../tools/interactive/grounding_tool.py) coordinates
tracking. The [pose backend](../tools/interactive/behaveagent_pose/backend.py)
connects the following stages.

1. [Detector training](../tools/interactive/behaveagent_pose/detector_training.py)
   estimates object centers. [Crop pose](../tools/interactive/behaveagent_pose/crop_pose.py)
   fits keypoints within a crop when the task needs them.
   [TrainingRun](../tools/interactive/behaveagent_pose/training.py) records
   optimizer steps, learning rates and checkpoint choices for both models.
   [Crop validation](../tools/interactive/behaveagent_pose/crop_validation.py)
   handles holdout, external scoring and optional k-fold calibration.
   [Crop geometry](../tools/interactive/behaveagent_pose/crop_geometry.py)
   fits the structural loss and identifies interchangeable landmarks.
2. [Detection](../tools/interactive/behaveagent_pose/detector.py) and
   [crop inference](../tools/interactive/behaveagent_pose/crop_inference.py)
   produce observations. [Assignment](../tools/interactive/behaveagent_pose/assignment.py)
   associates them across frames. Inspect [linking and gap handling](../tools/interactive/behaveagent_pose/linker.py)
   when an animal is occluded, reappears or changes apparent identity.
   Within one animal, [landmark assignment](../tools/interactive/behaveagent_pose/unordered_slots.py)
   uses [relative motion](../tools/interactive/behaveagent_pose/slot_motion.py).
   [Refinement](../tools/interactive/behaveagent_pose/refinement.py) flags repairs.
   The [pose guide](pose-tracking.md) describes the output conventions.
3. [Tracking outputs](../tools/interactive/tracking_outputs.py) names and
   writes the results. [Tracking state](../tools/interactive/tracking_state.py)
   connects those files to the experiment. For a saved model, compare the
   [model card](../tools/interactive/behaveagent_pose/model_cards.py) with
   the requested label order before interpreting coordinate columns.

Segmentation can also start from points. The [video segmenter](../tools/interactive/video_segment_tool.py)
uses a [NeuroSAM session](../neurosam/session.py) for mask propagation.
[Mask storage](../core/mask_store.py) handles the arrays and
[segmentation rendering](../tools/interactive/segmentation_rendering.py)
creates visual outputs. Record the [checkpoint](../neurosam/checkpoint.py)
used for any mask-based measurement.

## 4. From a track to a reported result

The [artifact registry](../core/artifact_registry.py) indexes the experiment's
inputs and outputs. [AnalysisSDK](../core/analysis_sdk.py) resolves a dataset
by ID and supplies coordinates, labels and frame rate to analysis code.
For the example measurement, check the landmark and arena boundaries, how
missing frames affect the denominator, and how frame counts are converted
to seconds. Follow the code through the [Python REPL](../core/repl.py),
[reported outputs](../core/repl_results.py) and
[derived artifacts](../core/derived_artifact_registry.py). The
[figure helpers](../core/analysis_figures.py) render analysis plots.

To reproduce a result, keep the experiment and the referenced model and
library files listed in [What to preserve](analysis.md#what-to-preserve).
The autosave alone cannot reconstruct external media.

## 5. Following a Discovery run

[DiscoveryRunner](../core/discovery.py) owns a run and its worker and model
clients. Start there for the order of operations. Its [internal package](../core/_discovery/)
separates each decision from the top-level run loop.

| Stage | Where to look |
| --- | --- |
| Configure roles and validate replies | [Configuration](../core/_discovery/config.py), [prompts](../core/_discovery/prompts.py) and [schemas](../core/_discovery/schemas.py) |
| Establish available evidence and measurements | [Survey](../core/_discovery/surveys.py), [preflight](../core/_discovery/preflight.py) and [definitions](../core/_discovery/definitions.py) |
| Plan, run and account for analyses | [Rounds](../core/_discovery/rounds.py), [scheduling](../core/_discovery/scheduling.py), [budget](../core/_discovery/budget.py) and [analysis worker](../core/discovery_analysis_worker.py) |
| Review evidence, stop or resume | [Evidence](../core/_discovery/evidence.py), [closure](../core/_discovery/closure.py) and [checkpoints](../core/_discovery/checkpoints.py) |

The [Discovery tests](../tests/discovery/) include examples of partial
results, retries and saved runs. The [development guide](development.md)
lists commands for running the tests and inspecting a local trace.
