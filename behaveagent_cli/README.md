# BehaveAgent CLI

The terminal and [desktop](../behaveagent_qt/README.md) share the agent,
experiments, tools and preferences. Follow the [Ubuntu installation
guide](../README.md#install) first.

## Run the CLI

From the checkout, run `./behaveagent` to open the default experiment. Add an
experiment ID to open or create a named workspace. The model override is
optional and should match your configured provider.

```bash
./behaveagent --experiment demo
./behaveagent --experiment demo --model gpt-5.4
```

The launcher uses `behaveai/bin/python` when that project environment exists.
It resolves the repository from the launcher's own location, so it can also be
called by absolute path from another working directory.

Run `./behaveagent --help` for the launch options.

```text
--experiment ID               open or create an experiment
--experiments-dir PATH        override the experiment collection
--settings-path PATH          override the shared user settings JSON
--model MODEL_ID              override the Direct API session model
--runtime direct|codex        override the session reasoning runtime
--codex-model MODEL_ID        override the Codex subscription model
--no-auto-open-reviews        leave new reviews pending
--no-color                    disable terminal color
--prompt TEXT                 submit an initial prompt, then stay interactive
--prompt-once TEXT            run one prompt, save the session and exit
--add PATH                    add a video or data file first (repeatable)
--discovery-once [GOAL]       run Discovery once, save the result and exit
--discovery-profile PROFILE   medium, high, max or ultimate
--discovery-parallel 1..6     number of parallel analyses
--discovery-resume RUN_DIR    resume a saved Discovery run
--discovery-validation MODE   exploratory or strict
--discovery-dataset-memory    inherit earlier directions and findings
--discovery-fresh             start without prior-run memory
```

For scripts and servers without a display, run one prompt and check the exit
status: 0 done, 1 error, 2 a decision or review is needed, 130 interrupted.

```bash
./behaveagent --experiment demo --add "/data/session 01.mp4" \
  --prompt-once "Track the nose and tail base, then report the distance traveled."
```

The agent pauses for reviews and model choices by default. For an unattended
run, first set `/settings set review/policy autonomous --global`.

Use the Discovery flags with `--discovery-once`. This command assumes that
`demo` already contains the relevant videos or tables and a configured model.

```bash
./behaveagent --experiment demo \
  --discovery-once "Compare center occupancy across sessions for each animal" \
  --discovery-profile medium --discovery-parallel 2 \
  --discovery-validation exploratory --discovery-fresh
```

Omitting `GOAL` uses the prepared experiment's saved goal. To resume, supply
`--discovery-once --discovery-resume RUN_DIR` with the original run directory.
One-shot mode saves the terminal job result even if the job was blocked or
failed. Check the [report and validation policy](../docs/analysis.md) before
interpreting the outputs.

Direct mode uses provider credentials or a local Ollama model. Codex mode
uses a separate Codex CLI sign-in. BehaveAgent does not switch from Codex to
direct billing automatically. Specialist tools can still call their configured
providers and incur charges.

## Start a conversation

Type normal text to send it to the agent. The following example uses a
configured model. Replace the path with your own video.

```text
/add "/absolute/path/to/video.mp4"
/files
Inspect representative frames and identify the paradigm.
/status
/quit
```

`/add` copies the input into the active experiment and registers it with the
shared experiment state, making an added video active. `/files` confirms what
is registered, while `/video` shows the active video or selects another one by
path.

Type `@` in a normal chat prompt to open a dropdown of files, videos, and
folders from the active experiment. Continue typing to filter, then press
`Tab` to insert the selected path. Paths containing spaces are quoted
automatically, and manually typed mentions remain supported:

```text
behaveagent> Compare @videos/session-1.mp4 with @"videos/session 2.mp4"
```

Selected files use the same shared registration and path-resolution backend as
the GUI, so the agent receives an unambiguous absolute experiment path.

The prompt returns when the active turn finishes. Watch the inline
progress indicators for tool calls, review requests and results. Press
`Ctrl-C` during a turn to request cancellation. Check the reasoning effort
with `/reasoning` and adjust it for supported models with `/reasoning medium`.

## Slash-command reference

`behaveagent_cli.commands.COMMAND_HELP` is the runtime command registry used by
`/help` and terminal completion. The command inventory below is checked against
that registry by the test suite.

<!-- cli-command-reference:start -->
| Command | Forms and purpose |
| --- | --- |
| `/help` | `/help` lists commands. `/help COMMAND` explains one. |
| `/model` | `/model` or `/model list` shows models. `/model use MODEL_ID` selects the session LLM. `/model default PROVIDER MODEL_ID` changes a provider default. |
| `/runtime` | `/runtime status`. `/runtime direct`. `/runtime codex`. `/runtime login`. `/runtime logout`. `/runtime models`. `/runtime model MODEL_ID_OR_DEFAULT`. |
| `/reasoning` | `/reasoning` shows the current effort. `/reasoning low`, `medium`, `high`, or `xhigh` changes it. The default is `high`. |
| `/settings` | `/settings list`. `/settings search QUERY`. `/settings get KEY`. `/settings set KEY VALUE [--global]`. `/settings reset KEY_OR_CATEGORY_OR_ALL [--global]`. `/settings secrets`. `/settings secret set PROVIDER`. `/settings secret clear PROVIDER`. |
| `/tools` | `/tools list`. `/tools enable KEY_OR_ALL [--global]`. `/tools disable KEY_OR_ALL [--global]`. |
| `/experiment` | `/experiment show`. `/experiment list`. `/experiment new ID [NAME]`. `/experiment use ID`. |
| `/save` | `/save [PATH]` saves the current shared conversation state. |
| `/load` | `/load PATH` loads a saved conversation. |
| `/resume` | Reloads the active experiment's autosave. |
| `/add` | `/add PATH` copies and registers a video or data file. |
| `/files` | Lists registered experiment videos and data files. |
| `/video` | `/video` shows the active video. `/video PATH` selects or opens one. |
| `/frame` | `/frame [VIDEO] [FRAME_INDEX]` extracts and opens an exact frame. |
| `/artifacts` | `/artifacts [KIND]` lists generated outputs and assigns display indices. |
| `/open` | `/open INDEX_OR_PATH` opens an artifact in a detached viewer. |
| `/reviews` | `/reviews [STATUS]` lists durable review jobs. |
| `/review` | `/review status [ID]`. `/review open [ID]`. `/review sheet [ID]`. `/review import ID FILE.npy [...]`. |
| `/approve` | `/approve [ID] [FILE.npy ...]` approves a review unchanged or with corrections. |
| `/reject` | `/reject [ID]` rejects a review and cancels its continuation. |
| `/discovery` | `/discovery [PROFILE] [--parallel 1..6\|--serial] [--dataset-memory\|--fresh] [GOAL]` starts bounded Discovery Mode; the shared default is 3 concurrent analyses and fresh prior-run memory. |
| `/skills` | List/show/create/edit/enable/disable/accept/reject/delete reusable skills. |
| `/protocols` | List/show/create/edit/enable/disable/accept/reject/delete reusable protocols. |
| `/definitions` | List/search/show/create/edit/status/delete operational definitions. |
| `/tracking-models` | List/show/edit/enable/disable/delete saved BehaveAgent tracking models. |
| `/jobs` | Shows active and queued work. |
| `/status` | Shows the experiment, model, reasoning, active video, pending gate, and job state. |
| `/cancel` | Cooperatively cancels the active agent or GPU job. |
| `/skip` | Requests that tracking skip the current video. |
| `/history` | `/history [COUNT]` shows compact conversation history. |
| `/clear` | `/clear` clears terminal output. `/clear conversation` clears the shared chat state. |
| `/quit` | Saves and exits the CLI. |
<!-- cli-command-reference:end -->

`/exit` is an alias for `/quit`, and `/stop` is an alias for `/cancel`. Use
`//text` to send a literal prompt beginning with `/`.

Type `/` to see commands and `Tab` to complete a suggestion. Model,
experiment, review, file and library choices come from the current session.
Use identifiers from the list commands to edit or reuse library entries.

```text
/skills [list|drafts]
/skills show ID
/skills create "TITLE" "CONTENT"
/skills set ID title|description|when-to-use|tags|content VALUE
/skills enable|disable|accept ID
/skills reject|delete ID --confirm

/protocols [list|drafts]
/protocols show ID
/protocols create "TITLE" "CONTENT"
/protocols set ID title|description|when-to-use|tags|content VALUE
/protocols enable|disable|accept ID
/protocols reject|delete ID --confirm

/definitions [list]
/definitions search QUERY
/definitions show ID
/definitions create "TERM" "DEFINITION"
/definitions set ID term|definition|aliases|scope|notes VALUE
/definitions status ID accepted|draft|superseded|disabled
/definitions delete ID --confirm

/tracking-models [list]
/tracking-models show MODEL_ID
/tracking-models enable|disable MODEL_ID
/tracking-models set MODEL_ID name|title|description|when-to-use|notes VALUE
/tracking-models delete MODEL_ID --confirm
```

Skills and protocols resolve IDs, exact titles, and filenames. `accept` moves a
draft into its library, while `reject` applies only to drafts. Destructive
reject and delete operations require the literal `--confirm` flag.

## Models, settings, and tools

### Codex

Install a compatible Codex CLI and sign in through its browser flow. To use
the default subscription model, run the following commands in BehaveAgent.

```text
/runtime login
/runtime status
/runtime models
/runtime model default
/runtime codex
```

The Codex CLI manages the login. `/runtime status` shows the resolved model
and checks compatibility with dynamic tools. Use `/runtime direct` to return
to a direct provider or Ollama.

### Direct providers

For example, configure Google by entering the secret at the hidden prompt
and selecting an available model.

```text
/settings secret set google
/settings secrets
/model list
/model use gemini-2.5-pro
```

Supported credential names are `openai`, `anthropic`, `google`, `seed-vl`
and `serp`. To remove a stored value, use `/settings secret clear PROVIDER`.
`/model default PROVIDER MODEL_ID` changes provider defaults. SEED-VL is
used for grounding. `image` and `paintpoint` configure the PaintPoint model.

### Ollama

Start a server with a model that supports tools. Choose its `ollama:MODEL_TAG`
entry from `/model list` with `/model use ollama:MODEL_TAG`. Vision requests
need a vision-capable model. The default endpoint is `http://localhost:11434/v1`.
Override `OLLAMA_BASE_URL` in `config.env` to use a different server.

The request profile records schema adaptation, inactivity timeout, retry count
and output cap. The corresponding overrides are `OLLAMA_ADAPT_TOOL_SCHEMAS`,
`OLLAMA_REQUEST_TIMEOUT_SECONDS`, `OLLAMA_MAX_RETRIES` and
`OLLAMA_MAX_OUTPUT_TOKENS`. A streaming call may outlast the inactivity timeout.

### Preferences

Ordinary setting changes are session-scoped and autosaved. `--global` writes
the shared durable user layer used by future GUI and CLI sessions. An existing
session override continues to take precedence until reset. Provider defaults
are owned by `config.env`; change them with `/model default` so the environment
and runtime setting remain synchronized.

Each background job captures a settings snapshot when it starts. Changes made
while a job runs apply to the next job. Three preferences that locate the saved session always use global scope.

```text
paths/sessions
session/autoload_enabled
session/autosave_filename
```

Restart the CLI after changing `paths/sessions`.

Tracking shows concise live stages and progress bars by default. Raw grounding
prompts, model responses, and backend logs and progress bars are available for
troubleshooting. Use the first command to enable verbose output and the second to switch it off.

```text
/settings set tracking/verbose_diagnostics true
/settings set tracking/verbose_diagnostics false
```

Warnings and Python tracebacks are written to `cli.log` in the folder of the
settings file. `/settings set cli/show_tool_details true` shows the full tool
output in the terminal.

## Shared state with the GUI

The CLI and GUI use the same durable user-preference JSON, normally
`~/.config/BehaveAgent/settings.json`, and the same experiment conversation
format. Only window geometry, state, and maximization remain platform-local.

The full GUI and full CLI are alternative single writers for an experiment's
`autosave.json`. Close one before opening the same experiment in the other.
Detached viewers, editors, file imports, and the durable review queue use
locks and are safe to invoke from the owning front end.

## Visual review

Anchor correction opens in a detached Qt sidecar so the terminal remains
responsive. Review decisions are durable under the experiment's
`long_term_memory/reviews/` directory:

```text
/reviews
/review open [REVIEW_ID]
/review sheet [REVIEW_ID]
/approve [REVIEW_ID]
/reject [REVIEW_ID]
/review import REVIEW_ID corrected.npy
```

A normal review progresses through
`pending → open → approved → resuming → resumed`. `rejected` is terminal.
For a `failed` review, correct the underlying problem and use
`/review open REVIEW_ID` again.

The agent asks about saved tracking models in chat. You can respond with
`use the one with run-08 in its name`, `fine-tune model 2`, `train fresh`, or
an unambiguous candidate number such as `1`. The shared agent interprets the
answer and keeps the pending choice in the normal experiment autosave until it
is resolved.

## Local traces and privacy

Each run can save local debugging records in its trace directory.

```text
<experiment>/logs/traces/<run_id>/
```

They can include model prompts and responses, tool inputs and results, and
bounded analysis-state snapshots. Treat the experiment directory as sensitive
research data and review traces before sharing it.
