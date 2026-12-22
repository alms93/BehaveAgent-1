# BehaveAgent desktop

After [installation](../README.md#install), run `./behaveagent --gui`
from the repository root in a graphical session.

## Start a study

1. Enter a name and choose **Create New Experiment**. To continue an existing
   experiment, select it and choose **Load Selected**.
2. In **Settings → Models & API**, choose a reasoning backend and model.
   If a Direct API key is missing, the app prompts for it before sending
   a message or opening Discovery. Only the selected provider is required.
   Enter additional keys for visual tools or literature search as needed.
   For segmentation, [select weights](../README.md#neurosam).
3. Use **Add data** in the gallery to import a video or a data file. Open a
   video and check orientation, resolution and which objects are visible.
4. Ask the agent for a measurement plan. Describe the subject, landmarks,
   time window, units and any frames to exclude. Request anchor review before
   training if keypoint definitions are uncertain.
5. Review the proposed points. Compare overlays on training and unseen frames,
   including difficult cases such as crossings. Use **Prev** and **Next** for
   frame-by-frame inspection. **Export Current View** saves a visual reference.
6. Inspect plots, tables and the analysis code before using a result. For a
   multi-object run marked incomplete, check which groups failed and retry
   those groups before interpreting comparisons.

**BA models** manages saved tracking models. **Skills** lets you review
reusable procedures and drafts. Keep enough context with each model or
procedure to decide when it is appropriate to reuse.

## Discovery Mode

Open **Discovery Mode** after adding data. Describe the question and choose
a profile and the number of parallel analyses. Use **Reuse existing artifacts
only** to prevent new tracking and GPU reruns. The validation setting and
prior-run memory are separate controls. Read the [analysis guide](../docs/analysis.md)
before comparing results across runs.

## Save and switch

| Action | Shortcut |
| --- | --- |
| Save a session | `Ctrl+S` |
| Load a session | `Ctrl+L` |
| Exit | `Ctrl+Q` |

Use **File → Switch Experiment** to change workspaces. Allow the current worker
to finish or cancel before switching. The [CLI](../behaveagent_cli/README.md)
uses the same session format and preferences. Close the desktop before
opening the same experiment in the terminal.

The default preferences file is `~/.config/BehaveAgent/settings.json`. Window
geometry is stored separately by Qt. The local `config.env` is shared by both
interfaces. Keep it private.
