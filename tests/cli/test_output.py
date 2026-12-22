"""Terminal text, tables and progress."""

from langchain_core.messages import AIMessage

from behaveagent_cli.render import TerminalRenderer
from core.agent_runtime import RuntimeEvent


def test_message_text_hides_provider_reasoning_and_function_blocks():
    message = AIMessage(
        content=[
            {
                "type": "reasoning",
                "id": "rs_test",
                "encrypted_content": "secret-provider-payload",
            },
            {"type": "text", "text": "Visible answer", "id": "msg_test"},
            {
                "type": "function_call",
                "id": "fc_test",
                "name": "python_repl_tool",
                "arguments": "{}",
            },
        ]
    )

    assert TerminalRenderer.message_text(message) == "Visible answer"


def test_assistant_markdown_wraps_instead_of_clipping_at_terminal_width():
    from io import StringIO

    from rich.console import Console

    renderer = TerminalRenderer()
    assert renderer.console is not None
    assert renderer.console.soft_wrap is False

    output = StringIO()
    console = Console(
        file=output,
        width=50,
        force_terminal=False,
        color_system=None,
        soft_wrap=False,
    )
    sentence = (
        "The 10 px/s candidate identifies roughly 17–26% of frames before "
        "applying the bout-duration requirement."
    )

    console.print(TerminalRenderer._assistant_renderable(sentence))

    rendered = output.getvalue()
    assert "bout-duration" in rendered
    assert "requirement." in rendered
    assert rendered.count("\n") > 2


def test_assistant_label_uses_behaveagent_brand_colors():
    renderer = TerminalRenderer(no_color=False)

    label = renderer._brand_label_renderable()

    assert str(label) == "behaveagent>"
    assert "#3b82f6" in str(label.spans[0].style)
    assert "#ef4444" in str(label.spans[1].style)


def test_plain_renderer_handles_an_empty_table(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None

    renderer.table(["ID", "Status"], [])

    output = capsys.readouterr().out
    assert "ID" in output
    assert "Status" in output


def test_tool_event_ends_partial_stream_before_printing_status(capsys):
    renderer = TerminalRenderer(
        no_color=True,
        render_markdown=False,
    )
    renderer.console = None

    renderer.runtime_event(RuntimeEvent(kind="token", text="Checking"))
    assert capsys.readouterr().out == "behaveagent>\n"

    renderer.runtime_event(
        RuntimeEvent(
            kind="tool",
            data={"tool": "tracking", "status": "running"},
        )
    )

    assert capsys.readouterr().out == "Checking\n→ tracking\n"
    assert renderer._streaming is False
    assert renderer._stream_buffer == ""


def test_fragmented_tokens_are_emitted_only_as_complete_lines(capsys):
    renderer = TerminalRenderer(
        no_color=True,
        render_markdown=False,
    )
    renderer.console = None

    renderer.runtime_event(RuntimeEvent(kind="token", text="I found"))
    assert capsys.readouterr().out == "behaveagent>\n"

    renderer.runtime_event(
        RuntimeEvent(
            kind="token",
            text=" the new video:\n\n- Duration: `186",
        )
    )
    assert capsys.readouterr().out == ("I found the new video:\n\n")

    renderer.runtime_event(RuntimeEvent(kind="token", text=".72 s`\n"))
    assert capsys.readouterr().out == "- Duration: `186.72 s`\n"
    assert renderer._stream_buffer == ""


def test_final_message_flushes_partial_stream_without_duplicate(capsys):
    from langchain_core.messages import AIMessage

    renderer = TerminalRenderer(
        no_color=True,
        render_markdown=False,
    )
    renderer.console = None

    renderer.runtime_event(RuntimeEvent(kind="token", text="Complete answer"))
    assert capsys.readouterr().out == "behaveagent>\n"

    renderer.runtime_event(
        RuntimeEvent(
            kind="message",
            data={"message": AIMessage(content="Complete answer")},
        )
    )

    assert capsys.readouterr().out == "Complete answer\n"
    assert renderer._streaming is False
    assert renderer._stream_buffer == ""


def test_finished_job_clears_runtime_state_without_printing(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None
    renderer._working = True
    renderer._tracking_progress = {
        "type": "tracking_progress",
        "stage": "inference",
        "current": 1,
        "total": 2,
    }

    renderer.runtime_event(RuntimeEvent(kind="finished", data={"status": "success"}))

    assert capsys.readouterr().out == ""
    assert renderer._working is False
    assert renderer._tracking_progress == {}


def test_streamed_assistant_response_uses_markdown_renderer(
    capsys,
    monkeypatch,
):
    from langchain_core.messages import AIMessage

    renderer = TerminalRenderer(
        no_color=True,
        render_markdown=True,
    )
    renderer.console = None
    rendered = []
    monkeypatch.setattr(
        renderer,
        "markdown",
        lambda text: rendered.append(text),
    )

    renderer.runtime_event(RuntimeEvent(kind="token", text="**Complete"))
    renderer.runtime_event(RuntimeEvent(kind="token", text=" answer**\n\n- item"))
    assert capsys.readouterr().out == ""

    renderer.runtime_event(
        RuntimeEvent(
            kind="message",
            data={"message": AIMessage(content="**Complete answer**\n\n- item")},
        )
    )

    assert capsys.readouterr().out == "behaveagent>\n"
    assert rendered == ["**Complete answer**\n\n- item"]
    assert renderer._streaming is False
    assert renderer._stream_buffer == ""


def test_tty_streamed_markdown_updates_live_before_final(
    monkeypatch,
):
    from langchain_core.messages import AIMessage

    class FakeConsole:
        is_terminal = True

        def __init__(self):
            self.lines = []

        def print(self, text, **_kwargs):
            self.lines.append(str(text))

    class FakeLive:
        instances = []

        def __init__(self, renderable, **kwargs):
            self.renderable = renderable
            self.transient = kwargs.get("transient", False)
            self.started = False
            self.stopped = False
            self.instances.append(self)

        def start(self, *, refresh):
            self.started = refresh

        def update(self, renderable, *, refresh):
            assert refresh is True
            self.renderable = renderable

        def stop(self):
            self.stopped = True

    monkeypatch.setattr("rich.live.Live", FakeLive)
    renderer = TerminalRenderer(
        no_color=False,
        render_markdown=True,
    )
    renderer.console = FakeConsole()
    monkeypatch.setattr(
        renderer,
        "_assistant_renderable",
        lambda text: f"markdown:{text}",
    )

    renderer.runtime_event(RuntimeEvent(kind="token", text="**Live"))
    live = FakeLive.instances[0]
    assert live.started is True
    assert live.renderable == "markdown:**Live"
    assert live.stopped is False

    renderer.runtime_event(
        RuntimeEvent(
            kind="message",
            data={"message": AIMessage(content="**Live answer**")},
        )
    )

    assert live.renderable == "markdown:**Live answer**"
    assert live.stopped is True
    assert live.transient is False
    assert renderer.console.lines == []


def test_working_status_is_bold_and_inline(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None
    try:
        renderer.runtime_event(RuntimeEvent(kind="status", text="Working"))

        assert capsys.readouterr().out == "Working...\n"
    finally:
        renderer.stop_working()

    assert capsys.readouterr().out == ""


def test_repeated_working_status_does_not_flicker_or_duplicate(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None

    renderer.runtime_event(RuntimeEvent(kind="status", text="Working"))
    renderer.runtime_event(RuntimeEvent(kind="status", text="Working"))

    assert capsys.readouterr().out == "Working...\n"
    renderer.stop_working()


def test_fading_working_commits_before_inline_live_progress(
    monkeypatch,
):
    class FakeConsole:
        is_terminal = True

        def __init__(self):
            self.lines = []

        def print(self, text, **_kwargs):
            self.lines.append(str(text))

    class FakeLive:
        instances = []

        def __init__(self, renderable, **_kwargs):
            self.renderable = renderable
            self.started = False
            self.stopped = False
            self.instances.append(self)

        def start(self, *, refresh):
            self.started = refresh

        def update(self, renderable, *, refresh):
            assert refresh is True
            self.renderable = renderable

        def stop(self):
            self.stopped = True

    monkeypatch.setattr("rich.live.Live", FakeLive)
    renderer = TerminalRenderer(no_color=False)
    renderer.console = FakeConsole()
    try:
        renderer.runtime_event(RuntimeEvent(kind="status", text="Working"))
        working_live = FakeLive.instances[0]
        assert working_live.started is True
        assert str(working_live.renderable) == "Working..."
        assert renderer.console.lines == []

        renderer.runtime_event(
            RuntimeEvent(
                kind="progress",
                data={
                    "type": "tracking_progress",
                    "stage": "training",
                    "training_phase": "detector",
                    "current": 30,
                    "total": 100,
                },
            )
        )
        progress_live = FakeLive.instances[1]
        assert working_live.stopped is True
        assert working_live.transient is True
        assert renderer.console.lines == ["Working..."]
        assert progress_live.started is True
        assert "Training detector" in str(progress_live.renderable)
        assert "30%" in str(progress_live.renderable)
    finally:
        renderer.stop_working()
        renderer._clear_tracking_progress()

    assert progress_live.stopped is True


def test_working_fade_uses_distinct_bold_colors():
    renderer = TerminalRenderer(no_color=False)

    renderer._working_phase = 0
    bright = renderer._working_renderable_locked()
    renderer._working_phase = 5
    dim = renderer._working_renderable_locked()

    assert str(bright) == str(dim) == "Working..."
    assert "bold" in str(bright.style)
    assert "bold" in str(dim.style)
    assert bright.style != dim.style


def test_tracking_training_progress_is_inline_without_json(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None

    renderer.runtime_event(
        RuntimeEvent(
            kind="progress",
            data={
                "type": "tracking_progress",
                "stage": "training",
                "training_phase": "detector",
                "current": 114,
                "total": 600,
                "epoch": 38,
                "epochs": 200,
                "loss": 0.11300496011972427,
                "best_loss": 0.13258121411005655,
            },
        )
    )

    output = capsys.readouterr().out
    assert "Training detector" in output
    assert "19%" in output
    assert "114/600" in output
    assert "epoch 38/200" in output
    assert "loss 0.113" in output
    assert "[tracking-ui]" not in output


def test_plain_inline_progress_is_throttled_to_milestones(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None
    base = {
        "type": "tracking_progress",
        "stage": "training",
        "training_phase": "detector",
        "total": 100,
    }

    renderer.runtime_event(RuntimeEvent(kind="progress", data={**base, "current": 31}))
    assert "31%" in capsys.readouterr().out

    renderer.runtime_event(RuntimeEvent(kind="progress", data={**base, "current": 35}))
    assert capsys.readouterr().out == ""

    renderer.runtime_event(RuntimeEvent(kind="progress", data={**base, "current": 40}))
    assert "40%" in capsys.readouterr().out


def test_tracking_grounding_progress_has_concise_stage_label(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None

    renderer.runtime_event(
        RuntimeEvent(
            kind="progress",
            data={
                "type": "tracking_progress",
                "stage": "initial_grounding",
                "grounding_stage": "segmenting_anchors",
                "current": 17,
                "total": 40,
            },
        )
    )

    output = capsys.readouterr().out
    assert "Segmenting anchors" in output
    assert "42%" in output
    assert "17/40" in output


def test_neurosam_progress_uses_shared_tracking_bar(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None

    renderer.runtime_event(
        RuntimeEvent(
            kind="progress",
            data={
                "type": "tracking_progress",
                "stage": "initial_grounding",
                "grounding_stage": "segmenting_video",
                "video": "mouse.mp4",
                "current": 25,
                "total": 100,
            },
        )
    )

    output = capsys.readouterr().out
    assert "NeuroSAM segmentation" in output
    assert "25%" in output
    assert "25/100" in output


def test_tracking_phase_and_video_completion_print_concise_summaries(capsys):
    renderer = TerminalRenderer(no_color=True)
    renderer.console = None

    renderer.runtime_event(
        RuntimeEvent(
            kind="progress",
            data={
                "type": "tracking_progress",
                "stage": "training",
                "training_phase": "detector",
                "current": 600,
                "total": 600,
                "best_loss": 0.08,
            },
        )
    )
    renderer.runtime_event(
        RuntimeEvent(
            kind="progress",
            data={
                "type": "tracking_progress",
                "stage": "training",
                "training_phase": "crop_pose",
                "current": 1,
                "total": 300,
            },
        )
    )
    phase_output = capsys.readouterr().out
    assert "Training detector" in phase_output
    assert ("✓ Detector training finished (600/600 iterations) · best loss 0.08") in phase_output
    assert "Training crop pose" in phase_output

    renderer.runtime_event(
        RuntimeEvent(
            kind="progress",
            data={
                "type": "tracking_progress",
                "stage": "completed_video",
                "video": "mouse.mp4",
            },
        )
    )

    output = capsys.readouterr().out
    assert "✓ Crop Pose training finished (1/300 iterations)" in output
    assert "✓ Tracking complete: mouse.mp4" in output
    assert "[tracking-ui]" not in output


def test_tables_keep_square_brackets(capsys):
    renderer = TerminalRenderer(no_color=True)

    renderer.table(["Name [x]", "Use"], [["mouse[ko]_trial1.mp4", "a[/b]c"]])

    output = capsys.readouterr().out
    assert "mouse[ko]_trial1.mp4" in output and "a[/b]c" in output and "Name [x]" in output


def test_tool_lines_state_the_step_and_one_error_sentence(capsys):
    renderer = TerminalRenderer(no_color=True)
    receipt = (
        'REPL_ERROR_SUMMARY\n{\n  "type": "missing_key"\n}\n'
        "Error: KeyError: 'speed'\nGenerated code: line 3 in <module>\n"
    )
    for status, details in (("running", "compare speed"), ("error", receipt), ("completed", "x" * 900)):
        renderer.runtime_event(
            RuntimeEvent(kind="tool", data={"tool": "python_repl_tool", "status": status, "details": details})
        )
    renderer.runtime_event(
        RuntimeEvent(kind="status", text="Running tools: Python", data={"tools": ["Python"]})
    )

    assert capsys.readouterr().out.splitlines() == [
        "→ Python: compare speed",
        "✗ Python failed: KeyError: 'speed'",
        "  BehaveAgent reads this error and can correct its code.",
        "✓ Python",
    ]


def test_answers_name_the_file_of_a_linked_plot(capsys):
    renderer = TerminalRenderer(no_color=True)

    renderer.markdown("Result\n\n![Speed](sandbox:/data/speed%20plot.png)")

    assert "Plot: Speed /data/speed plot.png" in capsys.readouterr().out
