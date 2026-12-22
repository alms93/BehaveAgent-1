"""Render inspection, tracking and model decision cards for the chat panel."""

import html
import json
import math
import os


class ChatCardsMixin:
    def _visual_inspect_frames_html(self, artifacts) -> str:
        if isinstance(artifacts, str):
            artifacts = [artifacts]
        paths = [p for p in (artifacts or []) if isinstance(p, str) and os.path.exists(p)]
        if not paths:
            return ""
        thumbs = []
        for idx, path in enumerate(paths[:8], start=1):
            uri = self._tool_thumbnail_data_uri(path)
            if not uri:
                continue
            label = html.escape(os.path.basename(path))
            onclick = html.escape(json.dumps(path), quote=True)
            thumbs.append(
                f"<div class='vlm-frame-thumb' onclick='return requestRevealArtifact({onclick})'>"
                f"<img src='{uri}' alt='VLM frame {idx}' title='{label}'>"
                f"<span>{idx}</span>"
                "</div>"
            )
        if not thumbs:
            return ""
        extra = ""
        if len(paths) > len(thumbs):
            extra = f"<div class='vlm-frame-more'>+{len(paths) - len(thumbs)}</div>"
        return (
            "<div class='vlm-frame-strip'>"
            "<div class='vlm-frame-title'>Frames sent to VLM</div>"
            "<div class='vlm-frame-row'>" + "".join(thumbs) + extra + "</div>"
            "</div>"
        )

    @staticmethod
    def _confidence_class(confidence: str) -> str:
        value = str(confidence or "").strip().lower()
        if value == "high":
            return "high"
        if value == "medium":
            return "medium"
        if value == "low":
            return "low"
        return "unknown"

    @staticmethod
    def _safe_pct(value) -> int:
        try:
            return max(0, min(100, int(round(float(value)))))
        except Exception:
            return 0

    def _paradigm_card_html(self, payload: dict) -> str:
        if not isinstance(payload, dict):
            return ""
        label = str(payload.get("label") or "unknown")
        family = str(payload.get("family") or "unknown")
        video_name = str(payload.get("video_name") or "")
        description = str(payload.get("description") or "")
        evidence = str(payload.get("evidence") or "")
        confidence = str(payload.get("confidence") or "")
        familiar = payload.get("familiar")
        known_text = (
            "recognized standard paradigm"
            if familiar is True
            else "observation-based label"
            if familiar is False
            else "classification"
        )
        scene = payload.get("scene") if isinstance(payload.get("scene"), dict) else {}
        behaviors = [str(v) for v in (scene.get("behaviors") or []) if v]
        goals = [str(v) for v in (payload.get("behavioral_goals") or []) if v]
        features = [v for v in (payload.get("suggested_features") or []) if isinstance(v, dict)]
        not_trackable = [v for v in (payload.get("not_trackable_features") or []) if isinstance(v, dict)]
        hypotheses = [v for v in (payload.get("hypotheses") or []) if isinstance(v, dict)]
        rationale = str(payload.get("rationale") or "")
        what_would_change = str(payload.get("what_would_change") or "")
        saved_path = str(payload.get("saved_path") or "")

        top_hypotheses = []
        for hyp in hypotheses[:5]:
            pct = self._safe_pct(hyp.get("confidence_pct"))
            top_hypotheses.append(
                "<div class='paradigm-hypothesis'>"
                "<div class='paradigm-hypothesis-row'>"
                f"<span>{html.escape(str(hyp.get('label') or '?'))}</span>"
                f"<strong>{pct}%</strong>"
                "</div>"
                "<div class='paradigm-meter'><div style='width: "
                f"{pct}%;'></div></div>"
                f"<p>{html.escape(str(hyp.get('evidence_for') or ''))}</p>"
                "</div>"
            )

        scene_items = [
            ("Species", scene.get("species")),
            ("Subjects", scene.get("subjects")),
            ("Camera", f"{scene.get('camera', '?')} · distance {scene.get('camera_distance_scale', '?')}/7"),
            ("Arena", scene.get("arena")),
        ]
        scene_html = "".join(
            "<div class='paradigm-scene-item'>"
            f"<span>{html.escape(str(label_text))}</span>"
            f"<strong>{html.escape(str(value or '?'))}</strong>"
            "</div>"
            for label_text, value in scene_items
            if value not in (None, "")
        )

        goals_html = "".join(f"<span>{html.escape(goal)}</span>" for goal in goals[:8])
        behaviors_html = "".join(f"<span>{html.escape(behavior)}</span>" for behavior in behaviors[:8])
        feature_html = "".join(
            "<div class='paradigm-feature'>"
            f"<strong>{html.escape(str(feature.get('name') or ''))}</strong>"
            f"<span>{html.escape(str(feature.get('description') or feature.get('rationale') or ''))}</span>"
            "</div>"
            for feature in features[:6]
        )
        hidden_html = "".join(
            f"<span>{html.escape(str(item.get('name') or ''))}</span>"
            for item in not_trackable[:8]
            if item.get("name")
        )
        saved_html = (
            f"<div class='paradigm-saved'>Saved report: <code>{html.escape(saved_path)}</code></div>"
            if saved_path
            else ""
        )
        confidence_class = self._confidence_class(confidence)
        behaviors_block = (
            "<div class='paradigm-section'><h4>Key Behaviors</h4>"
            f"<div class='paradigm-chip-row'>{behaviors_html}</div></div>"
            if behaviors_html
            else ""
        )
        goals_block = (
            "<div class='paradigm-section'><h4>Behavioral Goals</h4>"
            f"<div class='paradigm-chip-row goals'>{goals_html}</div></div>"
            if goals_html
            else ""
        )
        features_block = (
            "<div class='paradigm-section'><h4>Suggested Tracking Features</h4>"
            f"<div class='paradigm-feature-grid'>{feature_html}</div></div>"
            if feature_html
            else ""
        )
        hidden_block = (
            "<div class='paradigm-section subtle'><h4>Not Reliable From This View</h4>"
            f"<div class='paradigm-chip-row muted'>{hidden_html}</div></div>"
            if hidden_html
            else ""
        )
        what_would_change_block = (
            "<div class='paradigm-note'><strong>What would change this:</strong> "
            f"{html.escape(what_would_change)}</div>"
            if what_would_change
            else ""
        )
        rationale_block = (
            f"<div class='paradigm-note'><strong>Rationale:</strong> {html.escape(rationale)}</div>"
            if rationale
            else ""
        )

        return (
            "<div class='paradigm-card'>"
            "<div class='paradigm-hero'>"
            "<div>"
            "<div class='paradigm-kicker'>Experimental Paradigm</div>"
            f"<div class='paradigm-title'>{html.escape(label.replace('_', ' '))}</div>"
            f"<div class='paradigm-subtitle'>{html.escape(family)}"
            f"{' · ' + html.escape(video_name) if video_name else ''}</div>"
            "</div>"
            f"<div class='paradigm-confidence {confidence_class}'>{html.escape(confidence or 'unknown')}</div>"
            "</div>"
            f"<div class='paradigm-known'>{html.escape(known_text)}</div>"
            f"<p class='paradigm-description'>{html.escape(description)}</p>"
            f"<p class='paradigm-evidence'><strong>Why:</strong> {html.escape(evidence)}</p>"
            "<div class='paradigm-grid'>"
            f"<div class='paradigm-section'><h4>Scene</h4><div class='paradigm-scene-grid'>{scene_html}</div></div>"
            f"<div class='paradigm-section'><h4>Hypotheses</h4>{''.join(top_hypotheses)}</div>"
            "</div>"
            f"{behaviors_block}"
            f"{goals_block}"
            f"{features_block}"
            f"{hidden_block}"
            f"{what_would_change_block}"
            f"{rationale_block}"
            f"{saved_html}"
            "</div>"
        )

    def _tracking_model_decision_html(self, payload: dict) -> str:
        if not isinstance(payload, dict):
            return ""
        candidates = [item for item in (payload.get("candidates") or []) if isinstance(item, dict)]
        actions = {str(action) for action in (payload.get("actions") or [])}
        no_compatible_model = not candidates and payload.get("reason") == "no_compatible_saved_model"
        if not candidates and not no_compatible_model:
            return ""
        single = len(candidates) == 1
        video_name = html.escape(str(payload.get("video_name") or "video"))
        scope = str(payload.get("scope") or "single_video").replace("_", " ")
        frame_indices = payload.get("frame_indices") or []
        frames_text = ", ".join(str(v) for v in frame_indices[:8])
        candidate_html = []
        for idx, candidate in enumerate(candidates, start=1):
            model_id = str(candidate.get("id") or "").strip()
            title = str(candidate.get("title") or model_id or f"Model {idx}")
            score = candidate.get("match_score", 0)
            reasons = "; ".join(str(v) for v in (candidate.get("match_reasons") or []) if v)
            warning = html.escape(str(candidate.get("landmark_warning") or ""))
            warning_html = (
                f"<div class='model-choice-warning'><strong>Warning</strong> {warning}</div>"
                if warning
                else ""
            )
            preview_path = str(candidate.get("preview_path") or "")
            thumb_uri = self._tool_thumbnail_data_uri(preview_path, width=180, height=120)
            if thumb_uri and preview_path:
                preview_arg = html.escape(json.dumps(preview_path), quote=True)
                preview_html = (
                    "<div class='model-choice-preview model-choice-preview-clickable' "
                    "role='button' tabindex='0' title='Open preview image' aria-label='Open preview image' "
                    f"onclick='return openTrackingModelPreview({preview_arg})' "
                    f'onkeydown=\'if (event.key === "Enter" || event.key === " ") return openTrackingModelPreview({preview_arg});\'>'
                    f"<img src='{thumb_uri}' alt='Model preview'>"
                    "</div>"
                )
            else:
                preview_inner = (
                    f"<img src='{thumb_uri}' alt='Model preview'>"
                    if thumb_uri
                    else "<div class='model-choice-preview-empty'>Preview</div>"
                )
                preview_html = f"<div class='model-choice-preview'>{preview_inner}</div>"
            use_message = "use the previewed model" if single else f"use saved model {model_id}"
            fine_tune_message = (
                "fine-tune the previewed model" if single else f"fine-tune saved model {model_id}"
            )
            use_arg = html.escape(json.dumps(use_message), quote=True)
            fine_tune_arg = html.escape(json.dumps(fine_tune_message), quote=True)
            candidate_html.append(
                "<div class='model-choice-candidate'>"
                f"{preview_html}"
                "<div class='model-choice-info'>"
                f"<div class='model-choice-title'>{html.escape(title)}</div>"
                f"<div class='model-choice-id'>{html.escape(model_id)}</div>"
                f"<div class='model-choice-meta'>Score {html.escape(str(score))}{' · ' + html.escape(reasons) if reasons else ''}</div>"
                f"{warning_html}"
                "<div class='model-choice-actions'>"
                f"<button class='model-choice-button primary' onclick='return chooseTrackingModelAction({use_arg}, this)'>Use</button>"
                f"<button class='model-choice-button' onclick='return chooseTrackingModelAction({fine_tune_arg}, this)'>Fine-tune</button>"
                "</div>"
                "</div>"
                "</div>"
            )
        heading = (
            "No compatible saved model found"
            if no_compatible_model
            else "Use a saved model or train a new one?"
        )
        no_model_html = (
            "<div class='model-choice-meta'>Train a fresh model to continue tracking, or choose Something else.</div>"
            if no_compatible_model
            else ""
        )
        train_button_html = (
            f"<button class='model-choice-button train' onclick='return chooseTrackingModelAction({html.escape(json.dumps('train fresh'), quote=True)}, this)'>Train fresh</button>"
            if not actions or "train_fresh" in actions
            else ""
        )
        return (
            "<div class='model-choice-card'>"
            "<div class='model-choice-header'>"
            "<div>"
            "<div class='model-choice-kicker'>Saved model decision</div>"
            f"<div class='model-choice-heading'>{heading}</div>"
            f"<div class='model-choice-subtitle'>{video_name} · {html.escape(scope)}"
            f"{' · frames ' + html.escape(frames_text) if frames_text else ''}</div>"
            "</div>"
            "</div>"
            "<div class='model-choice-list'>" + "".join(candidate_html) + no_model_html + "</div>"
            "<div class='model-choice-footer'>"
            f"{train_button_html}"
            f"<button class='model-choice-button other' onclick='return chooseTrackingModelAction({html.escape(json.dumps(''), quote=True)}, this)'>Something else</button>"
            "</div>"
            "</div>"
        )

    def _tracking_stage_state(self, stage: str, current_stage: str) -> str:
        order = ["initial_grounding", "training", "refinement", "inference", "linking", "done"]
        aliases = {
            "completed_video": "done",
            "finalizing": "done",
            "skipped": "inference",
            "skip_requested": "inference",
        }
        current = aliases.get(current_stage, current_stage)
        stage = aliases.get(stage, stage)
        if current == stage:
            return "active"
        try:
            return "done" if order.index(current) > order.index(stage) else "pending"
        except ValueError:
            return "pending"

    def _tracking_loss_plot_html(self, progress: dict) -> str:
        if str(progress.get("stage") or "") != "training":
            return ""
        phase = str(progress.get("training_phase") or "model")
        histories = progress.get("loss_history_by_phase") or {}
        history = histories.get(phase) or []
        points = []
        for item in history:
            try:
                step = int(item.get("iteration") or item.get("step") or item.get("epoch", 0))
                loss = float(item.get("loss"))
            except Exception:
                continue
            if step <= 0 or not math.isfinite(loss):
                continue
            points.append((step, loss))
        if not points:
            return ""
        points = points[-80:]
        losses = [loss for _, loss in points]
        min_loss = min(losses)
        max_loss = max(losses)
        width = 220.0
        height = 48.0
        pad_x = 6.0
        pad_y = 6.0
        denom_x = max(len(points) - 1, 1)
        denom_y = max(max_loss - min_loss, 1e-9)
        svg_points = []
        for idx, (_, loss) in enumerate(points):
            x = pad_x + (idx / denom_x) * (width - 2 * pad_x)
            y = pad_y + ((max_loss - loss) / denom_y) * (height - 2 * pad_y)
            svg_points.append(f"{x:.1f},{y:.1f}")
        current_loss = losses[-1]
        try:
            best_loss = float(progress.get("best_loss"))
        except Exception:
            best_loss = min_loss
        label = f"loss {current_loss:.4g}"
        if math.isfinite(best_loss):
            label += f" · best {best_loss:.4g}"
        return (
            "<div class='tracking-loss-card'>"
            "<div class='tracking-loss-row'>"
            "<span>Loss / iteration</span>"
            f"<span>{html.escape(label)}</span>"
            "</div>"
            f"<svg class='tracking-loss-plot' viewBox='0 0 {int(width)} {int(height)}' preserveAspectRatio='none'>"
            "<line x1='6' y1='42' x2='214' y2='42' class='tracking-loss-axis'></line>"
            f"<polyline class='tracking-loss-line' points='{' '.join(svg_points)}'></polyline>"
            "</svg>"
            "</div>"
        )

    def _tracking_progress_html(self, progress: dict) -> str:
        current_stage = str(progress.get("stage") or "initial_grounding")
        current_video = str(progress.get("current_video") or progress.get("video") or "")
        video_count = int(progress.get("video_count") or 0)
        refinement_rounds = int(progress.get("rounds") or progress.get("refinement_rounds") or 0)
        refinement_round = int(progress.get("round") or 0)
        mode_label = (
            "Shared experiment model" if progress.get("mode") == "experiment_shared" else "Single video model"
        )
        stage_labels = [
            ("initial_grounding", "Initial grounding"),
            ("training", "Model training"),
            (
                "refinement",
                f"Refinement {refinement_round}/{refinement_rounds}" if refinement_rounds else "Refinement",
            ),
            ("inference", "Inference"),
        ]
        stages_html = []
        for key, label in stage_labels:
            state = self._tracking_stage_state(key, current_stage)
            stages_html.append(
                f"<div class='tracking-stage {state}'>"
                f"<span class='tracking-stage-dot'></span>"
                f"<span>{html.escape(label)}</span>"
                f"</div>"
            )

        current = int(progress.get("current") or 0)
        total = int(progress.get("total") or 0)
        percent = 0
        if total > 0:
            percent = max(0, min(100, int(round((current / float(total)) * 100))))
        progress_bar = ""
        if current_stage in {
            "initial_grounding",
            "training",
            "inference",
            "linking",
            "completed_video",
            "skipped",
            "skip_requested",
        }:
            progress_label = "Inference"
            if current_stage == "initial_grounding":
                grounding_stage = str(progress.get("grounding_stage") or "").strip().lower()
                progress_label = {
                    "locating_targets": "Locating targets",
                    "segmenting_anchors": "Segmenting anchors",
                    "segmenting_video": "NeuroSAM segmentation",
                    "linking_anchors": "Linking anchor identities",
                    "grounding_keypoints": "Grounding keypoints",
                }.get(grounding_stage, "Preparing tracking")
            elif current_stage == "training":
                phase = str(progress.get("training_phase") or "model").replace("_", " ")
                epoch = int(progress.get("epoch") or progress.get("current") or 0)
                epochs = int(progress.get("epochs") or progress.get("total") or 0)
                iteration = int(progress.get("iteration") or progress.get("current") or 0)
                iterations = int(progress.get("iterations") or progress.get("total") or 0)
                progress_label = f"{phase.title()} training"
                details = []
                if iteration and iterations:
                    details.append(f"iter {iteration}/{iterations}")
                if epoch and epochs:
                    details.append(f"epoch {epoch}/{epochs}")
                if details:
                    progress_label += " " + " · ".join(details)
            elif current_stage == "linking":
                progress_label = "Linking tracks"
            elif current_stage == "skip_requested":
                progress_label = "Skip requested"
            progress_bar = (
                "<div class='tracking-progress-row'>"
                f"<span>{html.escape(progress_label)}</span>"
                f"<span>{percent}%</span>"
                "</div>"
                "<div class='tracking-progress-track'>"
                f"<div class='tracking-progress-fill' style='width:{percent}%'></div>"
                "</div>"
            )
        loss_plot = self._tracking_loss_plot_html(progress)

        videos = progress.get("videos") or []
        if not videos and current_video:
            videos = [current_video]
        skipped = set(str(v) for v in progress.get("skipped", []) or [])
        video_status = {str(name): str(state) for name, state in (progress.get("video_status") or {}).items()}
        video_rows = []
        for idx, video in enumerate(videos):
            name = str(video)
            explicit_state = video_status.get(name)
            if explicit_state:
                row_state = explicit_state
                active_stage = str(progress.get("stage") or "")
                active_label = "Training" if active_stage == "training" else "Running"
                label = {
                    "active": active_label,
                    "done": "Done",
                    "skipped": "Skipped",
                    "pending": "Waiting",
                }.get(row_state, row_state.title())
            elif name in skipped:
                row_state = "skipped"
                label = "Skipped"
            elif current_video and name == current_video:
                row_state = "active"
                label = "Training" if str(progress.get("stage") or "") == "training" else "Running"
            elif current_video and idx < int(progress.get("video_index", 1) or 1) - 1:
                row_state = "done"
                label = "Done"
            else:
                row_state = "pending"
                label = "Waiting"
            skip_button = ""
            if row_state == "active" and bool(progress.get("skippable", False)):
                skip_button = (
                    f"<button class='tracking-skip-button' "
                    f"onclick='return requestSkipTrackingVideo({html.escape(json.dumps(name), quote=True)}, this)'>Skip</button>"
                )
            row_meter = ""
            if row_state == "active" and total > 0:
                row_meter = (
                    "<div class='tracking-video-meter'>"
                    f"<div class='tracking-video-meter-fill' style='width:{percent}%'></div>"
                    "</div>"
                )
            video_rows.append(
                f"<div class='tracking-video-row {row_state}'>"
                f"<span class='tracking-video-name'>{html.escape(name)}</span>"
                f"<span class='tracking-video-state'>{label}</span>"
                f"{skip_button}"
                f"{row_meter}"
                "</div>"
            )

        video_summary = ""
        if video_rows and current_stage != "training":
            count_text = f"{video_count} video(s)" if video_count else "Tracking video"
            video_summary = (
                "<div class='tracking-video-list'>"
                f"<div class='tracking-video-list-title'>{html.escape(count_text)}</div>"
                + "".join(video_rows)
                + "</div>"
            )

        return (
            "<div class='tracking-progress-card'>"
            "<div class='tracking-progress-header'>"
            "<div>"
            "<div class='tracking-progress-title'>Tracking pipeline</div>"
            f"<div class='tracking-progress-subtitle'>{html.escape(mode_label)}</div>"
            "</div>"
            "</div>"
            f"<div class='tracking-stage-list'>{''.join(stages_html)}</div>"
            f"{progress_bar}"
            f"{loss_plot}"
            f"{video_summary}"
            "</div>"
        )

    def _merge_tracking_progress(self, progress: dict, tool_id: str = "") -> dict:
        state = dict(self._tracking_progress_state.get(tool_id) or {})
        state.update({k: v for k, v in progress.items() if v not in (None, "")})
        videos = list(state.get("videos") or [])
        current_video = str(progress.get("current_video") or progress.get("video") or "")
        if current_video and current_video not in videos:
            videos.append(current_video)
        state["videos"] = videos

        status_by_video = dict(state.get("video_status") or {})
        stage = str(progress.get("stage") or "")
        if stage == "training":
            phase = str(progress.get("training_phase") or "model")
            try:
                epoch = int(progress.get("epoch") or progress.get("current") or 0)
                iteration = int(
                    progress.get("iteration") or progress.get("step") or progress.get("current") or 0
                )
                loss = float(progress.get("loss"))
            except Exception:
                epoch = 0
                iteration = 0
                loss = float("nan")
            step = iteration or epoch
            if step > 0 and math.isfinite(loss):
                histories = dict(state.get("loss_history_by_phase") or {})
                history = list(histories.get(phase) or [])
                last_step = (
                    int(
                        history[-1].get("iteration") or history[-1].get("step") or history[-1].get("epoch", 0)
                    )
                    if history
                    else 0
                )
                if history and step < last_step:
                    history = []
                if history and step == int(
                    history[-1].get("iteration") or history[-1].get("step") or history[-1].get("epoch", 0)
                ):
                    history[-1] = {"epoch": epoch, "iteration": iteration, "loss": loss}
                else:
                    history.append({"epoch": epoch, "iteration": iteration, "loss": loss})
                histories[phase] = history[-160:]
                state["loss_history_by_phase"] = histories
                state["current_training_phase"] = phase
        if current_video:
            if stage in {"completed_video", "done"}:
                status_by_video[current_video] = "done"
            elif stage in {"skipped"}:
                status_by_video[current_video] = "skipped"
            elif stage in {
                "initial_grounding",
                "training",
                "refinement",
                "inference",
                "linking",
                "finalizing",
                "skip_requested",
            }:
                status_by_video[current_video] = "active"
        for skipped_video in progress.get("skipped", []) or []:
            status_by_video[str(skipped_video)] = "skipped"
        if current_video and stage in {
            "initial_grounding",
            "training",
            "refinement",
            "inference",
        }:
            for name in videos:
                status_by_video.setdefault(str(name), "pending")
        state["video_status"] = status_by_video
        self._tracking_progress_state[tool_id] = state
        return state

    def _tool_running_extra_html(self, tool_name: str, status: str, progress: dict) -> str:
        if status == "running" and tool_name == "python_repl_tool":
            return """
                <div class="analysis-running-card">
                    <div class="analysis-running-chart" aria-hidden="true">
                        <div class="analysis-running-bar b1"></div>
                        <div class="analysis-running-bar b2"></div>
                        <div class="analysis-running-bar b3"></div>
                        <div class="analysis-running-bar b4"></div>
                        <div class="analysis-running-bar b5"></div>
                    </div>
                    <div class="analysis-running-text">
                        <div class="analysis-running-title">Analyzing the data</div>
                        <div class="analysis-running-copy">Computing metrics and building figures from the experiment data.</div>
                    </div>
                </div>
            """
        if status != "running" or tool_name != "tracking_and_pose_estimation":
            return ""
        if progress.get("type") == "tracking_progress":
            return self._tracking_progress_html(progress)
        return """
            <div class="tool-break-card">
                <div class="tool-break-illustration" aria-hidden="true">
                    <div class="tool-break-steam left"></div>
                    <div class="tool-break-steam mid"></div>
                    <div class="tool-break-steam right"></div>
                    <div class="tool-break-cup"></div>
                    <div class="tool-break-saucer"></div>
                </div>
                <div class="tool-break-text">
                    <div class="tool-break-title">Coffee break suggested</div>
                    <div class="tool-break-copy">Pose-estimation can take a couple of minutes depending on video length. Good time to grab a coffee and stretch.</div>
                </div>
            </div>
        """

    def _self_correction_card_html(self) -> str:
        return """
            <div class="self-correction-illustrated-card">
                <div class="self-correction-illustration" aria-hidden="true">
                    <div class="self-correction-gear big"></div>
                    <div class="self-correction-gear small"></div>
                    <div class="self-correction-pulse"></div>
                </div>
                <div class="self-correction-text">
                    <div class="self-correction-title">Adjusting the analysis</div>
                    <div class="self-correction-copy">The code hit a snag; BehaveAgent is reading the error and refining its approach. Earlier results and plots are preserved.</div>
                </div>
            </div>
        """

    def _tool_card_html(
        self,
        tool_id: str,
        record: dict,
        *,
        progress: dict,
        terminal: bool = False,
        model_decision_payload=None,
        paradigm_card_payload=None,
        repl_result_payload=None,
    ) -> str:
        """Render a single execution without changing its status or progress history."""
        tool_name = record["name"]
        display_tool_name = self._display_tool_name(tool_name)
        status = record["status"]
        details = record["details"]
        normalized_artifacts = record["artifacts"]
        pointing_details_payload = record["pointing_details"]

        status_class = {
            "running": "running",
            "completed": "completed",
            "error": "error",
            "cancelled": "cancelled",
            "interrupted": "cancelled",
            "blocked": "cancelled",
        }.get(status, "running")
        # Intermediate REPL errors can be corrected within the same turn.
        self_correction = tool_name == "python_repl_tool" and status == "error" and not terminal
        if self_correction:
            status_class = "self-correction"

        icon = {
            "running": "⚙️",
            "completed": "✅",
            "error": "❌",
            "cancelled": "🛑",
            "interrupted": "🛑",
            "blocked": "⏸️",
        }.get(status, "⚙️")
        if self_correction:
            icon = "🛠️"

        details_html = ""
        if details and not progress and not self_correction:
            # Truncate before escaping to avoid splitting an HTML entity.
            text = details[:150] + "..." if len(details) > 150 else details
            details_html = f"<div class='tool-details'>{html.escape(text)}</div>"

        status_title = status.title() if status else "Running"
        if self_correction:
            status_title = "Self-correction..."
        running_animation_html = ""
        if status == "running" and tool_name not in ("tracking_and_pose_estimation", "python_repl_tool"):
            running_animation_html = """
                <div class="running-mouse-track">
                    <div class="running-mouse">🐭</div>
                </div>
            """
        extra_html = self._tool_running_extra_html(tool_name, status, progress)
        if self_correction:
            extra_html = self._self_correction_card_html() + extra_html
        if tool_name == "visual_inspect_tool":
            extra_html += self._visual_inspect_frames_html(normalized_artifacts)
        if repl_result_payload:
            extra_html += self._repl_result_memory_html(repl_result_payload, normalized_artifacts)
        if pointing_details_payload and status in ("completed", "error", "cancelled"):
            extra_html += self._pointing_tool_details_html(pointing_details_payload)
        decision_html = ""
        if model_decision_payload:
            decision_html = self._tracking_model_decision_html(model_decision_payload)
        if paradigm_card_payload:
            decision_html += self._paradigm_card_html(paradigm_card_payload)
        stop_button_html = ""
        if status == "running":
            stop_button_html = (
                f'<button class="tool-stop-button" '
                f"onclick='return requestStopTool({html.escape(json.dumps(tool_id), quote=True)}, {html.escape(json.dumps(tool_name), quote=True)}, this)'>Stop</button>"
            )

        return f"""
        <div class="message message-tool" id="{html.escape(tool_id, quote=True)}">
            <div class="tool-card {status_class}">
                <div class="tool-header">
                    <span class="tool-icon">{icon}</span>
                    <span class="tool-name">{html.escape(display_tool_name)}</span>
                    <span class="tool-status-text">{html.escape(status_title)}</span>
                    {"<div class='mini-spinner'></div>" if status == "running" else ""}
                    {stop_button_html}
                </div>
                {running_animation_html}
                {extra_html}
                {decision_html}
                {details_html}
            </div>
        </div>
        """
