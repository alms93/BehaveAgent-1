<h1><img src="themes/logo_r.png" width="64" alt="BehaveAgent logo" align="absmiddle"> BehaveAgent</h1>

**An AI agent for behavior and neuroscience**

<a href="docs/media/BehaveAgent_promo.mp4"><img src="docs/media/BehaveAgent_preview.gif" width="100%" alt="BehaveAgent labels frames, tracks mice, applies a rule it was taught, trains models for a new experiment and tests its own hypotheses"></a>

[Website and documentation](https://behaveagent.github.io/) and [video](docs/media/BehaveAgent_promo.mp4) (1 min 22 s, with sound)

BehaveAgent analyzes animal behavior and electrophysiology. Add your recordings
and describe your question in plain words. The agent plans the work, trains the
tracking models it needs, writes and runs the analysis code, and saves every
step so you can check it. Use it in the [desktop app](behaveagent_qt/README.md)
or in the [terminal](behaveagent_cli/README.md). Both share the same experiments.

## What it does

### 1. Autonomous pose and tracking models

BehaveAgent labels frames, trains a pose model and tracks your recordings with
it. Review and correct the keypoints, or let it work on its own. It segments and
follows animals and objects with [NEUROSAM](#neurosam), our model for rodent
videos with close contact, occlusion and infrared light.

**Example.** From one request, it labeled 25 frames, trained a pose model in
91 seconds, tracked 12 recordings and compared the groups in 11.5 minutes.

### 2. Learning from experience and user interaction

After a study, BehaveAgent saves its pose models, scoring code and definitions
of behaviors in a library and can reuse them in the next study. Explain a rule
once, and it applies the rule in later studies too.

**Example.** With the library of an earlier study, it labeled no new frames,
compared with 88 on average without it. After it was taught a rule for wall
rearing, its agreement with human raters (F1) was 0.69 in the next study,
compared with 0.08 when it was not taught.

### 3. End-to-end long horizon discovery

Start from raw videos and neural signals, such as local field potentials.
BehaveAgent labels frames, trains the pose models and tracks every recording.
Then give it one goal and it can work for hours. It surveys the data, proposes
hypotheses, tests them and follows up on its own results. It reports what the
data support and what stays open.

**Example.** On 59 recordings of mice facing a robot predator, it labeled 100
frames, trained a mouse model and a robot model and tracked all recordings in
88 minutes. In a second run of 6.3 hours, it made 17 surveys, proposed 12
hypotheses and added 3 follow-up questions.

## Install

You need Ubuntu 24.04 (x86-64), Python 3.12, an NVIDIA GPU with a driver for
CUDA 12.8 and about 20 GB of free space, plus room for your data.

```bash
sudo apt update
sudo apt install git python3.12-venv ffmpeg libgl1 libegl1 libxkbcommon-x11-0 \
  libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-xkb1 libnss3 libasound2t64
git clone https://github.com/alms93/BehaveAgent.git
cd BehaveAgent
./install.sh
```

The script creates its own Python environment, installs the packages and tests
your GPU. You do not need to activate anything.

## Start

```bash
./behaveagent --gui                 # desktop app
./behaveagent --experiment demo     # terminal
```

### Connect the models

| For | What you need |
| --- | --- |
| Reasoning | One of these: an OpenAI, Anthropic or Google key, a [Codex](behaveagent_cli/README.md) login, or a local Ollama model that can call tools. |
| Labeling frames | A **Google key**. Gemini labels the frames by default. You can switch to SEED-VL (its own key), Molmo (on your GPU) or label by hand. |
| Segmentation | A one-time download of the [weights](#neurosam). No key. |
| Literature search | Optional. A SERP API key. |

The desktop app asks for a missing reasoning key before it sends your first
message. In the terminal, use these commands and paste the key when asked.

```text
/settings secret set google
/model list
/model use MODEL_ID
```

Keys are stored in `config.env` on your computer. Never share this file.

### Ask your first question

Add a video with **Add data** in the desktop app, or with `/add` in the terminal.

```text
/add "/path/to/session 01.mp4"
```

Then ask, for example:

```text
How long does the mouse stay in the center of the arena?
Show me your definition and the labeled frames before you track.
```

For electrophysiology, add the signal file as well. CSV, NumPy and EEGLAB
(`.set`) files work. State the sampling rate and when the signal starts in the video.

```text
Column 2 of the CSV file is the prefrontal field potential at 1,024 Hz.
It starts with the first video frame. Compare theta power between running and rest.
```

Always look at the tracks on frames that were not used for training before you
trust a number. The [analysis guide](docs/analysis.md) shows what to check.

## NEUROSAM

NEUROSAM segments and follows animals in behavioral videos. We fine-tuned it
from SAM 2 on more than 3,000 clips from 20 public rodent datasets. The code is
part of BehaveAgent. We will release the weights in a separate repository and
link them here. Until then, download the public SAM 2.1 weights, which run with
the same code.

```bash
./behaveai/bin/python -m neurosam.checkpoint large
```

Restart BehaveAgent after the download. Smaller models and your own weights are
described in [Advanced setup](docs/advanced-setup.md#segmentation-weights).

## Your data

Experiments, logs and results stay on your computer in
`conversation_histories/`. Back up this folder yourself. The online models you
choose receive prompts, frames and results, so use only data you may share with
them. The agent runs Python with your user rights, so use inputs you trust.

## Documentation

- [Desktop app](behaveagent_qt/README.md) and [terminal commands](behaveagent_cli/README.md)
- [Pose tracking and landmarks](docs/pose-tracking.md)
- [Checking an analysis, Discovery and reproducibility](docs/analysis.md)
- [Advanced setup](docs/advanced-setup.md): other weights, Molmo, upscaling, CUDA extension
- [Architecture](docs/architecture.md) and [development](docs/development.md)

## Citation

If you use BehaveAgent, please cite the preprint.

Aljović A, Lin Z, Wang W, et al. An autonomous AI agent for universal behavior
analysis. bioRxiv (2025). <https://doi.org/10.1101/2025.05.15.653585>

## Questions

Open an [issue on GitHub](https://github.com/alms93/BehaveAgent/issues).

## License and credits

BehaveAgent is released under the [MIT license](LICENSE). NEUROSAM is based on
SAM 2 by Meta (Apache License 2.0). See the
[third-party notices](THIRD_PARTY_NOTICES.md). The video in
[`docs/media`](docs/media/BehaveAgent_promo.mp4) shows our own open field
recordings and public recordings from
[Sturman et al., 2020](https://doi.org/10.5281/zenodo.3608658) and
[Cho et al., 2024](https://doi.org/10.12751/g-node.2q1eh7), both CC BY 4.0. The
runs were shortened.
