"""Manage experiment imports, gallery updates, video overlays and report artifacts."""

import os
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
)

from behaveagent_qt.artifact_presentation import result_artifacts_for_display
from behaveagent_qt.widgets.video_player import VideoPlayer
from core.experiment_data import (
    DOCUMENT_EXTENSIONS,
    GALLERY_DATA_SUFFIXES,
    IMAGE_EXTENSIONS,
    IMAGE_SUFFIXES,
    TEXT_DATA_EXTENSIONS,
    VIDEO_EXTENSIONS,
    VIDEO_SUFFIXES,
    experiment_mention_inventory,
    is_video_path,
    register_data_file,
    register_video,
)
from core.experiment_data import import_path as import_experiment_path

_TEXT_PREVIEW_SUFFIXES = frozenset(DOCUMENT_EXTENSIONS + TEXT_DATA_EXTENSIONS) - {".pdf"}


def compute_video_status_badges(analysis_data: dict) -> dict:
    """Map video basename -> status badge text; videos without state get none."""
    badges: dict[str, str] = {}
    if not isinstance(analysis_data, dict):
        return badges
    badge_for_status = {
        "completed": "✓ tracked",
        "incomplete": "⚠ incomplete",
        "cancelled": "✗ rejected",
        "pending": "⏳ pending",
    }
    tracking_state = analysis_data.get("tracking_state")
    status_map = tracking_state.get("tracking_status") if isinstance(tracking_state, dict) else None
    if isinstance(status_map, dict):
        for name, status in status_map.items():
            badge = badge_for_status.get(str(status or "").strip().lower())
            if badge and name:
                badges[os.path.basename(str(name))] = badge
    pending_actions = analysis_data.get("pending_actions")
    pending_actions = pending_actions if isinstance(pending_actions, dict) else {}
    for action_type in ("anchor_review", "pointing_review"):
        request = pending_actions.get(action_type)
        if not isinstance(request, dict) or not request:
            continue
        names = []
        for key in ("raw_video_path", "media_path", "video_path"):
            value = request.get(key)
            if value:
                names.append(os.path.basename(str(value)))
        entries = request.get("entries")
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            value = (
                entry.get("video_path")
                or entry.get("raw_video_path")
                or entry.get("media_path")
                or entry.get("display_name")
            )
            if value:
                names.append(os.path.basename(str(value)))
        for name in names:
            if name:
                badges[name] = "⏳ pending review"
    active = analysis_data.get("active_video_path") or analysis_data.get("video_path")
    if active:
        name = os.path.basename(str(active))
        if name:
            existing = badges.get(name)
            badges[name] = f"● active · {existing}" if existing else "● active"
    return badges


class MediaMixin:
    def _register_video_in_analysis_data(self, video_path: str, make_active: bool = True):
        """Register the current experiment video so tools can discover it reliably."""
        analysis_data = self._apply_experiment_context(self.final_state.setdefault("analysis_data", {}))
        register_video(analysis_data, video_path, make_active=make_active)

    def _set_default_video_from_experiment_folder(self):
        """Use the first available experiment video when no current video is selected."""
        analysis_data = self._apply_experiment_context(self.final_state.setdefault("analysis_data", {}))
        current_video = analysis_data.get("video_path")
        if current_video and os.path.exists(current_video):
            return

        video_candidates: list[str] = []
        for folder in self._gallery_source_folders():
            if not os.path.isdir(folder):
                continue
            video_candidates.extend(
                str(Path(folder) / name)
                for name in os.listdir(folder)
                if name.lower().endswith(VIDEO_EXTENSIONS)
            )
        video_candidates = sorted(set(video_candidates))
        if video_candidates:
            self._register_video_in_analysis_data(video_candidates[0])

    def _gallery_source_folders(self) -> list[str]:
        """Return folders whose videos should appear in the gallery."""
        folders: list[str] = []
        if self.current_experiment_id:
            exp_root = self.experiment_manager.get_experiment_path(self.current_experiment_id)
            videos_dir = self.experiment_manager.get_videos_path(self.current_experiment_id)
            data_dir = self.experiment_manager.get_data_path(self.current_experiment_id)
            folders.extend([str(videos_dir), str(data_dir), str(exp_root)])
        else:
            folders.append(self.settings.get("paths/videos", "videos"))
        deduped: list[str] = []
        seen: set[str] = set()
        for folder in folders:
            resolved = str(Path(folder).expanduser().resolve())
            if resolved not in seen:
                deduped.append(resolved)
                seen.add(resolved)
        return deduped

    def _refresh_video_gallery_watcher(self):
        """Track active gallery folders for automatic refresh."""
        current_dirs = self._video_gallery_watcher.directories()
        if current_dirs:
            self._video_gallery_watcher.removePaths(current_dirs)
        watchable_dirs = [folder for folder in self._gallery_source_folders() if os.path.isdir(folder)]
        if watchable_dirs:
            self._video_gallery_watcher.addPaths(watchable_dirs)

    def _schedule_video_gallery_refresh(self):
        """Debounce gallery refreshes from file system changes."""
        self._video_gallery_refresh_timer.start(250)

    def _gallery_listing_snapshot(self) -> tuple:
        """Cheap listing (names + mtimes) of the files the gallery displays.

        Mirrors ``_load_videos_to_gallery``: videos from every gallery source
        folder, data files only from the experiment data folder. The autosave
        file, dotfiles, and temp files are excluded so routine autosaves do not
        register as gallery changes.
        """
        autosave_name = "autosave.json"
        if getattr(self, "settings", None) is not None:
            autosave_name = str(self.settings.get("session/autosave_filename", "autosave.json"))
        data_dir = None
        if self.current_experiment_id:
            data_dir = str(
                self.experiment_manager.get_data_path(self.current_experiment_id).expanduser().resolve()
            )
        entries: list[tuple[str, float]] = []
        for folder in self._gallery_source_folders():
            allowed = VIDEO_SUFFIXES | GALLERY_DATA_SUFFIXES if folder == data_dir else VIDEO_SUFFIXES
            try:
                names = os.listdir(folder)
            except OSError:
                continue
            for name in names:
                if name.startswith(".") or name.endswith(".tmp") or name == autosave_name:
                    continue
                if os.path.splitext(name)[1].lower() not in allowed:
                    continue
                path = os.path.join(folder, name)
                try:
                    if os.path.isfile(path):
                        entries.append((path, os.path.getmtime(path)))
                except OSError:
                    continue
        return tuple(sorted(entries))

    def _refresh_video_gallery_if_changed(self):
        """Rebuild the gallery only when the underlying file listing changed."""
        snapshot = self._gallery_listing_snapshot()
        if snapshot == self.__dict__.get("_last_gallery_snapshot"):
            return
        self._last_gallery_snapshot = snapshot
        self._load_videos_to_gallery()

    @staticmethod
    def _is_video_path(path: str) -> bool:
        return is_video_path(path)

    def _register_data_file_in_analysis_data(
        self,
        file_path: str,
        *,
        make_active: bool = True,
        created_by: str = "add_data",
    ):
        """Register a non-video experiment file so the agent can discover it."""
        analysis_data = self._apply_experiment_context(self.final_state.setdefault("analysis_data", {}))
        try:
            register_data_file(
                analysis_data,
                file_path,
                make_active=make_active,
                created_by=created_by,
            )
        except FileNotFoundError:
            return

    def _sync_experiment_data_files(self):
        """Mirror files already present in the experiment data folder into agent state."""
        if not self.current_experiment_id:
            return
        data_dir = self.experiment_manager.get_data_path(self.current_experiment_id)
        if not data_dir.exists():
            return
        for path in sorted(data_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in GALLERY_DATA_SUFFIXES:
                self._register_data_file_in_analysis_data(
                    str(path),
                    make_active=False,
                    created_by="data_dir_sync",
                )

    def _import_path_to_experiment(self, source_path: str) -> str:
        """Copy an opened file into the current experiment."""
        if not self.current_experiment_id:
            return source_path
        return import_experiment_path(
            source_path,
            experiment_manager=self.experiment_manager,
            experiment_id=self.current_experiment_id,
        )

    def _resolve_result_artifact_path(self, artifact_path: str) -> str | None:
        if not isinstance(artifact_path, str) or not artifact_path:
            return None
        if os.path.isabs(artifact_path):
            return artifact_path if os.path.isfile(artifact_path) else None

        roots = []
        if self.current_experiment_id:
            experiment = self.experiment_manager.get_experiment_path(self.current_experiment_id)
            roots.extend((experiment, experiment / "plots"))
        roots.extend((Path(__file__).resolve().parents[1], Path.cwd()))
        for root in roots:
            candidate = root / artifact_path
            if os.path.isfile(candidate):
                return str(candidate.resolve())
        return None

    def _artifact_belongs_to_current_experiment(self, path: str) -> bool:
        if not self.current_experiment_id:
            return False
        try:
            root = self.experiment_manager.get_experiment_path(self.current_experiment_id)
            return Path(path).resolve().is_relative_to(root.resolve())
        except (OSError, RuntimeError, ValueError):
            return False

    def _experiment_result_paths(self, artifacts):
        """Resolve both live and restored tool output within the active experiment."""
        for artifact in artifacts:
            path = self._resolve_result_artifact_path(artifact)
            if path and self._artifact_belongs_to_current_experiment(path):
                yield path

    def _add_result_artifacts(self, paths):
        """Add a result bundle with one report-panel layout/resize pass."""
        normalized_paths = []
        seen = {os.path.abspath(os.path.normpath(artifact[1])) for artifact in self.report_panel.artifacts}
        for path in paths or []:
            if not path:
                continue
            normalized = os.path.abspath(os.path.normpath(path))
            if normalized in seen:
                continue
            seen.add(normalized)
            normalized_paths.append(normalized)
        if not normalized_paths:
            return

        add_artifacts = getattr(self.report_panel, "add_artifacts", None)
        if callable(add_artifacts):
            add_artifacts(normalized_paths)
            return

        # Panels without bulk updates receive one artifact at a time.
        for normalized in normalized_paths:
            lower = normalized.lower()
            if lower.endswith(IMAGE_EXTENSIONS):
                self.report_panel.add_image(normalized)
            elif lower.endswith(VIDEO_EXTENSIONS):
                self.report_panel.add_video(normalized)
            elif lower.endswith((".log", ".txt", ".json", ".md", ".csv")):
                add_file = getattr(self.report_panel, "add_file", None)
                if callable(add_file):
                    add_file(normalized)
        self.report_panel.sort_artifacts_by_recent()

    @staticmethod
    def _overlay_result_has_coordinates(result: dict | None) -> bool:
        if not isinstance(result, dict):
            return False
        coordinate_paths = result.get("coordinate_paths")
        if not isinstance(coordinate_paths, dict):
            return False
        return any(bool(coordinate_paths.get(key)) for key in ("filtered", "raw"))

    @staticmethod
    def _path_tokens_for_overlay_match(path: str | None) -> set[str]:
        tokens: set[str] = set()
        if not isinstance(path, str) or not path:
            return tokens
        try:
            path_obj = Path(path).expanduser()
        except Exception:
            return tokens
        tokens.add(path_obj.name.lower())
        tokens.add(path_obj.stem.lower())
        try:
            tokens.add(str(path_obj.resolve()).lower())
        except Exception:
            tokens.add(os.path.abspath(os.path.normpath(str(path_obj))).lower())
        return {token for token in tokens if token}

    def _tracking_result_matches_video(self, result: dict, video_path: str) -> bool:
        if not self._overlay_result_has_coordinates(result):
            return False
        target_tokens = self._path_tokens_for_overlay_match(video_path)
        if not target_tokens:
            return False

        candidate_tokens: set[str] = set()
        for key in (
            "video_path",
            "video_name",
            "raw_video_path",
            "source_video",
            "input_video",
            "output_video",
            "metadata_path",
        ):
            candidate_tokens.update(self._path_tokens_for_overlay_match(result.get(key)))

        coordinate_paths = result.get("coordinate_paths") or {}
        if isinstance(coordinate_paths, dict):
            for coord_path in coordinate_paths.values():
                candidate_tokens.update(self._path_tokens_for_overlay_match(coord_path))
                if isinstance(coord_path, str) and coord_path:
                    try:
                        coord_parent = Path(coord_path).expanduser().parent
                        candidate_tokens.add(coord_parent.name.lower())
                    except Exception:
                        pass

        return bool(target_tokens & candidate_tokens)

    def _iter_tracking_overlay_results(self, analysis_data: dict):
        tracking_state = analysis_data.get("tracking_state", {})
        if isinstance(tracking_state, dict):
            for result in (tracking_state.get("tracking_results") or {}).values():
                if self._overlay_result_has_coordinates(result):
                    yield result

    def _tracking_overlays_for_video(self, video_path: str | None):
        if not video_path:
            return None
        analysis_data = self.final_state.get("analysis_data", {})
        video_name = os.path.basename(video_path)

        tracking_state = analysis_data.get("tracking_state", {})
        if isinstance(tracking_state, dict):
            direct_result = (tracking_state.get("tracking_results") or {}).get(video_name)
            if self._overlay_result_has_coordinates(direct_result):
                return direct_result

        seen_ids: set[int] = set()
        matches: list[dict] = []
        for result in self._iter_tracking_overlay_results(analysis_data):
            result_id = id(result)
            if result_id in seen_ids:
                continue
            seen_ids.add(result_id)
            if self._tracking_result_matches_video(result, video_path):
                matches.append(result)
        if matches:
            return matches[0]

        videos = analysis_data.get("video_metadata", {}).get("videos", {})
        videos_count = len(videos) if isinstance(videos, dict) else 0
        if videos_count <= 1:
            all_results = []
            seen_ids.clear()
            for result in self._iter_tracking_overlay_results(analysis_data):
                result_id = id(result)
                if result_id in seen_ids:
                    continue
                seen_ids.add(result_id)
                all_results.append(result)
            if len(all_results) == 1:
                return all_results[0]
        return None

    def _apply_latest_overlays_to_video_player(self):
        """Apply overlays for the video currently open in the player."""
        if self.video_player is None:
            return
        video_path = getattr(self.video_player, "video_path", None) or self.current_video_path
        tracking_overlays = self._tracking_overlays_for_video(video_path)
        if tracking_overlays:
            self.video_player.load_tracking_overlays(tracking_overlays)
        else:
            self.video_player.clear_tracking_overlays()
        if self._latest_segmentation_overlays:
            self.video_player.load_segmentation_overlays(self._latest_segmentation_overlays)

    def _extract_plots_from_messages(self):
        """Extract image/video artifacts from tool messages and add to the results panel."""
        if not self.current_experiment_id:
            return

        self.report_panel.clear_artifacts()

        exp_path = self.experiment_manager.get_experiment_path(self.current_experiment_id)
        exp_plots_dir = exp_path / "plots"

        display_paths = []
        for message in self.final_state.get("messages", []):
            if getattr(message, "type", None) != "tool":
                continue
            artifacts = result_artifacts_for_display(
                getattr(message, "name", ""), getattr(message, "artifact", None)
            )
            display_paths.extend(
                path
                for path in self._experiment_result_paths(artifacts)
                if path.lower().endswith(IMAGE_EXTENSIONS + VIDEO_EXTENSIONS)
            )

        if exp_plots_dir.is_dir():
            display_paths.extend(
                str(plot)
                for plot in sorted(exp_plots_dir.iterdir())
                if plot.name.lower().endswith(IMAGE_EXTENSIONS) and plot.is_file()
            )
        self._add_result_artifacts(display_paths)

    def _on_gallery_video_selected(self, video_path: str):
        """Handle video selection from gallery - open in popup dialog"""
        self.current_video_path = video_path
        self._register_video_in_analysis_data(video_path)
        self._show_video_player_dialog(video_path)

    def _on_gallery_generated_video_selected(self, video_path: str):
        """Open a generated video artifact without making it the active analysis video."""
        self.current_video_path = video_path
        self._show_video_player_dialog(video_path)

    def _on_gallery_data_file_selected(self, file_path: str):
        """Handle data file selection from the Data panel."""
        self._register_data_file_in_analysis_data(file_path)
        self._show_data_file_preview(file_path)
        self.status_bar.showMessage(f"Opened data file: {os.path.basename(file_path)}")

    def _on_tracking_model_preview_requested(self, preview_path: str):
        resolved = self._resolve_result_artifact_path(preview_path) or preview_path
        self._show_data_file_preview(resolved)

    def _show_data_file_preview(self, file_path: str):
        """Open a manually added Data-panel file without adding it to Analysis results."""
        if not os.path.exists(file_path):
            QMessageBox.warning(self, "Data File", f"File does not exist:\n{file_path}")
            return
        suffix = Path(file_path).suffix.lower()
        if suffix in _TEXT_PREVIEW_SUFFIXES:
            self._show_text_data_file_dialog(file_path)
            return
        if suffix in IMAGE_SUFFIXES:
            self._show_image_data_file_dialog(file_path)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(file_path))

    def _show_text_data_file_dialog(self, file_path: str):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Data file - {Path(file_path).name}")
        dialog.setMinimumSize(900, 650)

        layout = QVBoxLayout(dialog)
        title_label = QLabel(Path(file_path).name)
        title_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #212529;")
        layout.addWidget(title_label)

        viewer = QPlainTextEdit()
        viewer.setReadOnly(True)
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as handle:
                viewer.setPlainText(handle.read())
        except OSError as exc:
            viewer.setPlainText(f"Could not read file: {exc}")
        layout.addWidget(viewer, stretch=1)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.close)
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)
        dialog.exec()
        dialog.deleteLater()

    def _show_image_data_file_dialog(self, file_path: str):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Data image - {Path(file_path).name}")
        dialog.setMinimumSize(900, 650)

        layout = QVBoxLayout(dialog)
        title_label = QLabel(Path(file_path).name)
        title_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #212529;")
        layout.addWidget(title_label)

        pixmap = QPixmap(file_path)
        image_label = QLabel()
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if pixmap.isNull():
            image_label.setText(f"Could not load image: {Path(file_path).name}")
        else:
            image_label.setPixmap(
                pixmap.scaled(
                    1100,
                    800,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(image_label)
        layout.addWidget(scroll, stretch=1)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.close)
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)
        dialog.exec()
        dialog.deleteLater()

    def _show_video_player_dialog(self, video_path: str):
        """Show video player in a popup dialog"""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Video: {os.path.basename(video_path)}")
        dialog.setMinimumSize(920, 640)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)

        video_player = VideoPlayer(dialog)
        try:
            if not video_player.load_video(video_path):
                QMessageBox.warning(self, "Error", f"Failed to load video: {video_path}")
                return
            self.video_player = video_player
            layout.addWidget(video_player)
            self._apply_latest_overlays_to_video_player()
            self._discover_and_apply_masks_for_video(video_path)
            video_player.back_to_gallery_requested.connect(dialog.close)
            dialog.exec()
        finally:
            self.video_player = None
            video_player.close()
            dialog.deleteLater()

    def _discover_and_apply_masks_for_video(self, video_path: str):
        """Auto-discover segmentation masks under the experiment long_term_memory (not global repo LTM)."""
        if self.video_player is None:
            return
        video_stem = os.path.splitext(os.path.basename(video_path))[0]
        analysis_data = self.final_state.get("analysis_data", {})

        candidates: list[str] = []
        if self.current_experiment_id:
            exp_ltm = self.experiment_manager.get_long_term_memory_path(self.current_experiment_id)
            mask_dir = exp_ltm / "masks" / video_stem
            candidates.append(str(mask_dir / "segmentation_masks.h5d"))

        ltm_from_state = analysis_data.get("long_term_memory_dir")
        if ltm_from_state:
            mask_dir = os.path.join(ltm_from_state, "masks", video_stem)
            p = os.path.join(mask_dir, "segmentation_masks.h5d")
            if p not in candidates:
                candidates.append(p)

        for masks_npy in candidates:
            if os.path.exists(masks_npy):
                self.video_player.overlay.set_lazy_masks(masks_npy)
                self.video_player.refresh_display()
                return

    def _load_videos_to_gallery(self):
        """Load videos from folder and analysis data to gallery"""
        self.video_gallery.clear()
        self._sync_experiment_data_files()
        self._refresh_video_gallery_watcher()
        for videos_folder in self._gallery_source_folders():
            if os.path.exists(videos_folder):
                self.video_gallery.add_videos_from_folder(videos_folder, recursive=False)
        if self.current_experiment_id:
            data_dir = self.experiment_manager.get_data_path(self.current_experiment_id)
            self.video_gallery.add_data_files_from_folder(str(data_dir), recursive=False)
        self._set_default_video_from_experiment_folder()

        if hasattr(self, "final_state"):
            self.video_gallery.add_generated_videos(self.final_state.get("analysis_data", {}))
            context = self.final_state.get("analysis_data", {}).get("analysis_context", {})
            for item in context.get("data_files") or []:
                if isinstance(item, dict) and item.get("path"):
                    self.video_gallery.add_data_file(str(item["path"]))
        self._update_video_gallery_statuses()
        self._update_chat_video_mentions()

    def _update_video_gallery_statuses(self):
        """Refresh per-video badges in the gallery from current analysis state."""
        gallery = getattr(self, "video_gallery", None)
        set_video_statuses = getattr(gallery, "set_video_statuses", None)
        if not callable(set_video_statuses):
            return
        final_state = getattr(self, "final_state", None)
        analysis_data = final_state.get("analysis_data", {}) if isinstance(final_state, dict) else {}
        set_video_statuses(compute_video_status_badges(analysis_data))

    def _update_chat_video_mentions(self):
        """Populate @-mention autocomplete with media files and folders from the active experiment."""
        exp_root = None
        if self.current_experiment_id:
            exp_root = self.experiment_manager.get_experiment_path(self.current_experiment_id)
        analysis_data = self.final_state.get("analysis_data", {})
        media_names = list(
            experiment_mention_inventory(
                analysis_data,
                experiment_root=exp_root,
                search_roots=self._gallery_source_folders(),
            )
        )
        if hasattr(self, "chat_panel") and self.chat_panel is not None:
            self.chat_panel.set_video_mentions(media_names)

    def _add_data_to_experiment(self):
        """Add one or more files to the active experiment."""
        if self.current_experiment_id:
            default_dir = str(self.experiment_manager.get_experiment_path(self.current_experiment_id))
        else:
            default_dir = self.settings.get("paths/videos", "videos")
        selected_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add data to experiment",
            default_dir,
            "Supported Files (*.mp4 *.avi *.mov *.mkv *.webm *.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff *.pdf *.txt *.md *.csv *.tsv *.json *.yaml *.yml *.xml *.npy *.npz);;All Files (*)",
        )
        self._start_data_import(selected_paths)

    def _on_gallery_files_dropped(self, paths):
        self._start_data_import([str(path) for path in (paths or []) if path and os.path.isfile(str(path))])

    def _start_data_import(self, selected_paths):
        """Import files into the experiment on a background thread with progress."""
        selected_paths = [str(path) for path in (selected_paths or []) if path]
        if not selected_paths:
            return
        if self._data_import_progress_dialog is not None:
            self.status_bar.showMessage("An import is already in progress.")
            return

        total = len(selected_paths)
        cancel_event = threading.Event()
        dialog = QProgressDialog("Importing…", "Cancel", 0, total, self)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(cancel_event.set)
        dialog.setValue(0)
        self._data_import_progress_dialog = dialog

        paths = tuple(selected_paths)

        def worker() -> None:
            imported: list[str] = []
            failed: list[tuple[str, str]] = []
            for index, source_path in enumerate(paths):
                if cancel_event.is_set():
                    break
                self.data_import_progress.emit(
                    index,
                    total,
                    os.path.basename(source_path),
                )
                try:
                    imported.append(self._import_path_to_experiment(source_path))
                except Exception as exc:
                    failed.append((source_path, str(exc)))
            self.data_import_finished.emit(imported, failed)

        threading.Thread(
            target=worker,
            name="behaveagent-data-import",
            daemon=True,
        ).start()

    def _on_data_import_progress(self, index: int, total: int, name: str):
        dialog = self._data_import_progress_dialog
        if dialog is None:
            return
        dialog.setLabelText(f"Importing {name}… ({index + 1}/{total})")
        dialog.setValue(index)

    def _on_data_import_finished(self, imported_paths, failed):
        """Register imported files and refresh the gallery on the GUI thread."""
        dialog = self._data_import_progress_dialog
        self._data_import_progress_dialog = None
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()

        imported_paths = list(imported_paths or [])
        failed = list(failed or [])
        first_video_path: str | None = None
        has_active_video = bool(self.final_state.get("analysis_data", {}).get("video_path"))
        for imported_path in imported_paths:
            try:
                if self._is_video_path(imported_path):
                    if first_video_path is None:
                        first_video_path = imported_path
                    self._register_video_in_analysis_data(
                        imported_path,
                        make_active=not has_active_video and imported_path == first_video_path,
                    )
                    self.video_gallery.add_video(imported_path)
                else:
                    self._register_data_file_in_analysis_data(imported_path)
                    self.video_gallery.add_data_file(imported_path)
            except Exception as exc:
                failed.append((imported_path, str(exc)))

        if has_active_video is False and first_video_path is not None:
            self.current_video_path = first_video_path
        self._load_videos_to_gallery()
        self._update_chat_video_mentions()
        if failed:
            details = "\n".join(f"{os.path.basename(path)}: {error}" for path, error in failed[:5])
            QMessageBox.warning(self, "Add Data", f"Some files could not be added:\n{details}")
        if imported_paths:
            self.status_bar.showMessage(f"Added {len(imported_paths)} file(s) to the experiment.")
            self._autosave_now("autosaving after adding data")
