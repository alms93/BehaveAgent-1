# Developing BehaveAgent

Work from a writable checkout. Follow the [Ubuntu prerequisites](../README.md#install)
and run the commands below at the repository root.

```bash
./install.sh --dev
./behaveai/bin/python -m pip check
./behaveai/bin/ruff check .
./behaveai/bin/ruff format --check .
./behaveai/bin/python -m pytest -q
```

The default suite uses fixtures and simulated provider responses. The live
agent test is opt-in, calls OpenAI and may incur charges. Keep
`BEHAVEAGENT_RUN_LIVE_AGENT_BENCHMARK` unset for normal checks. A quick test of
the graph, REPL and result handling uses a synthetic center-occupancy example.

```bash
./behaveai/bin/python -m pytest -q \
  tests/analysis/test_benchmark.py::test_agent_graph_center_periphery_benchmark_context_loop
```

For a walkthrough from the selected video to a saved result, see
[Architecture and data flow](architecture.md). Run the focused tests for
the change, then the complete suite. The training smoke tests use a small
synthetic dataset and require CUDA. No pretrained weights are needed.

```bash
./behaveai/bin/python -m pytest -q tests/discovery
./behaveai/bin/python -m pytest -q tests/tracking/test_pose_training.py
./behaveai/bin/python -m pytest -q tests/gui
```

The tests are grouped by the part of BehaveAgent they check.

| Folder | What it covers |
| --- | --- |
| `tests/agent` | Context, turns, models, prompts, skills, sessions and settings |
| `tests/analysis` | Generated Python, analysis helpers, registered results and libraries |
| `tests/grounding` | Pointing, seed points, anchors and visual inspection |
| `tests/tracking` | Pose training, landmark identity, segmentation and saved models |
| `tests/discovery` | Definitions, evidence, scheduling and reports of Discovery runs |
| `tests/gui` | Main window, chat, media panels and dialogs |
| `tests/cli` | Terminal commands, output and the review queue |

Add a test to the file of its topic. Qt runs without a display because
`tests/conftest.py` selects the offscreen platform.

[ruff.toml](../ruff.toml) sets the Python version, import order and style
checks. Run `./behaveai/bin/ruff format` on edited files. Keep the vendored
SAM 2 source out of formatting changes. If modifying the bundled code,
retain its license and document the change in the
[third-party notices](../THIRD_PARTY_NOTICES.md).

## Source map

| Area | Start here |
| --- | --- |
| Agent turns, routing and tool calls | [graph.py](../graph.py), [tool registry](../tools/registry.py), [interactive wrappers](../interactive_tools.py) |
| Prompts, models and shared preferences | [prompt.py](../prompt.py), [LLM adapters](../core/llm.py), [runtime settings](../core/runtime_settings.py) |
| Session state, experiment roots and output paths | [session runtime](../core/session_runtime.py), [experiment manager](../core/experiments.py), [artifact paths](../core/artifact_paths.py) |
| Tracking and review | [grounding](../tools/interactive/grounding_tool.py), [pose backend](../tools/interactive/behaveagent_pose/), [review continuation](../tools/interactive/tracking_review.py) |
| Segmentation | [checkpoint selection](../neurosam/checkpoint.py), [session](../neurosam/session.py), [video tool](../tools/interactive/video_segment_tool.py) |
| Quantitative work | [analysis SDK](../core/analysis_sdk.py), [REPL](../core/repl.py), [Discovery](../core/discovery.py) |
| User interfaces | [CLI](../behaveagent_cli/), [PyQt6](../behaveagent_qt/) |

Both interfaces use the shared session and agent runtimes. Put behavior
that applies to both in those layers and cover it with a regression test.
Keep displays, dialogs and terminal rendering in the corresponding front end.

## Working with reviewed anchors

For a single-subject experiment, inspect which previously approved annotations
would be used for shared training. This command reads the reviewed files and
prints an inventory without training or registering a model.

```bash
./behaveai/bin/python -m tools.train_reviewed_anchor_model \
  --experiment-root conversation_histories/demo --dry-run
```

Check the video paths, keypoints and number of frames. Omit `--dry-run` to
train on CUDA and register the model.

For a standalone preview, use `--anchors` with a JSON export from the
review dialog or `--review-bundle` with a saved `*_anchor_review.json`.
Replace the example path with your own export.

```bash
./behaveai/bin/python -m tools.test_behaveagent_model \
  --anchors recording_anchors.json --holdout-every 3 --output-dir preview
```

This example withholds every third usable anchor frame, including its
bounding boxes. Compare the training and held-out errors in the terminal
and inspect the overlay in `preview/`. The saved evaluation array retains
the original points. This checks performance within a recording. Use
separate recordings to assess generalization to new videos.

## Rerunning Discovery from a completed landscape

The [landscape fork utility](../tools/dev/prepare_discovery_landscape_fork.py)
starts a new experiment from a completed survey that passed its breadth
check. Replace `RUN_ID` with a directory name from the source experiment
and choose an unused target name.

```bash
./behaveai/bin/python -m tools.dev.prepare_discovery_landscape_fork \
  --experiments-dir conversation_histories --source-experiment demo \
  --source-run-dir conversation_histories/demo/long_term_memory/discovery/RUN_ID \
  --target-experiment demo_rerun
```

The utility writes a new session and `DISCOVERY_RUN_PLAN.json`. It links
the source `data/` and `videos/` files into the new experiment on the same
filesystem. Treat those inputs as read-only because in-place edits affect
both experiments. External inputs still refer to their original locations.
Open the new experiment and check its plan before resuming Discovery.

## Inspecting a PaintPoint request

The optional comparison tool reads a saved head-refinement stage, source
montage, anchor-review JSON, video and reviewed manual coordinates. Use a
single-video experiment that retained these diagnostics. The dry run writes
the paired prompts and images locally without contacting the provider.

```bash
./behaveai/bin/python -m tools.dev.paintpoint_fewshot_compare \
  --experiment-dir conversation_histories/demo --dry-run
```

Pass `--stage-summary` to choose a specific saved stage and `--out-dir` to
choose an output directory. Running without `--dry-run` sends images to
Gemini and can incur charges. Keep the output with the experiment.

## Exporting the prompts

The prompts live in the code: the system prompt in [prompt.py](../prompt.py),
the tool descriptions in the tools and the auxiliary prompts beside the
functions that send them. One command collects them all in one document.

```bash
./behaveai/bin/python -m tools.dev.export_prompts
```

It writes `Prompts.md` and JSON files with source locations and hashes to
`prompt_export/`, which Git ignores. To see whether a saved export still
matches the code, for example the one supplied with a publication, compare it.

```bash
./behaveai/bin/python -m tools.dev.export_prompts --check --out PATH_TO_EXPORT
```

The check compares prompt hashes and ignores the generation time. Library
versions replace `{REPL_ENVIRONMENT}` at runtime.

## Updating dependencies

`requirements.txt` installs the application. The files under `requirements/`
add tests, Molmo, super-resolution or the optional CUDA build tools.
`requirements/constraints.txt` pins their combined dependency set for
CPython 3.12 on Ubuntu x86-64. A constraint by itself does not install an
optional package.

To review an update, edit the direct requirements and use `uv` in Bash
after the base environment is installed. The command omits the existing
constraints and avoids the isolated BasicSR build that downloads another
copy of PyTorch.

```bash
set -o pipefail
candidate=$(mktemp)
{
  sed '/^-c /d' requirements.txt
  sed '/^-r /d' requirements/{dev,molmo,superres,cuda-build}.txt
} | uv pip compile - --python ./behaveai/bin/python --no-header --no-annotate \
  --no-build-isolation-package basicsr > "$candidate"
diff -u <(tail -n +3 requirements/constraints.txt) "$candidate"
```

Review any differences. Replace the pins below the two comment lines only
after the resolver succeeds. Test the installer, both interfaces and the
affected optional groups in a fresh clone. Confirm `git status --short`
contains no local data or credentials.

## Troubleshooting

- **CUDA unavailable.** Run `nvidia-smi` and check GPU visibility in the
  same terminal. Check `./behaveai/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'`.
  The optional extension additionally needs matching compiler tools.
- **Qt fails to start.** Use an Ubuntu desktop session and install the
  display libraries listed in the README. The offscreen test setting is for
  automated checks. To see the application, launch it in a regular terminal.
- **Missing masks.** Check the selected checkpoint and architecture, then
  restart the interface. An extension warning about mask cleanup can be
  addressed with the [optional build](advanced-setup.md#cuda-extension).
- **Unexpected provider.** Use `/runtime status`, `/model list` and
  `/settings secrets`. Shell variables take precedence over values loaded
  from `config.env` and then `.env` when the application starts.
- **Troubleshooting a run.** Use `./behaveai/bin/python -m tools.dev.trace_explorer
  conversation_histories/EXPERIMENT_ID` for a local trace report. Redact
  inputs, outputs and local paths before sharing any diagnostic file.
