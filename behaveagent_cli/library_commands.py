"""Manage skills, protocols, operational definitions and trained tracking models."""

from __future__ import annotations

import json
from typing import Any


class LibraryCommandsMixin:
    def _manage_skill_library(
        self,
        args: list[str],
        *,
        protocols: bool,
    ) -> None:
        from core.skill_library import (
            accept_skill_draft,
            delete_skill,
            find_skill,
            is_skill_draft,
            list_skills,
            save_skill,
        )

        label = "protocol" if protocols else "skill"
        command = "protocols" if protocols else "skills"
        setting_key = "paths/protocols" if protocols else "paths/skills"
        library_dir = self.settings.get(setting_key)
        seed_defaults = not protocols
        action = args[0].lower() if args else "list"
        if action in {"list", "ls", "drafts"}:
            items = list_skills(library_dir, seed_defaults=seed_defaults)
            if action == "drafts":
                items = [item for item in items if is_skill_draft(item)]
            self.renderer.table(
                ["ID", "Title", "Status", "Enabled", "When to use"],
                [
                    [
                        item.get("id", ""),
                        item.get("title", ""),
                        "draft" if is_skill_draft(item) else "library",
                        bool(item.get("enabled", False)),
                        item.get("when_to_use", ""),
                    ]
                    for item in items
                ],
            )
            return
        if action in {"show", "get"}:
            if len(args) != 2:
                raise ValueError(f"Usage: /{command} show ID")
            item = find_skill(
                args[1],
                skills_dir=library_dir,
                seed_defaults=seed_defaults,
                include_disabled=True,
            )
            if item is None:
                raise ValueError(f"{label.title()} {args[1]!r} was not found.")
            self.renderer.print(json.dumps(item, indent=2, default=str))
            return
        if action == "create":
            if len(args) < 3:
                raise ValueError(f'Usage: /{command} create "TITLE" "CONTENT"')
            if not args[1].strip():
                raise ValueError(f"{label.title()} title cannot be empty.")
            saved = save_skill(
                skills_dir=library_dir,
                title=args[1].strip(),
                content=" ".join(args[2:]).strip(),
                enabled=True,
                skill_type="protocol" if protocols else "skill",
            )
            self.renderer.success(f"Created {label} {saved.get('id')}.")
            return

        if len(args) < 2:
            raise ValueError(f"Usage: /{command} [list|show|create|set|enable|disable|accept|reject|delete]")
        item = find_skill(
            args[1],
            skills_dir=library_dir,
            seed_defaults=seed_defaults,
            include_disabled=True,
        )
        if item is None:
            raise ValueError(f"{label.title()} {args[1]!r} was not found.")
        if action in {"enable", "disable"}:
            saved = save_skill(
                skills_dir=library_dir,
                title=item.get("title", ""),
                description=item.get("description", ""),
                when_to_use=item.get("when_to_use", ""),
                tags=list(item.get("tags") or []),
                content=item.get("content", ""),
                enabled=action == "enable",
                existing_path=item.get("file_path"),
                skill_type=item.get("type") or ("protocol" if protocols else "skill"),
                revises=item.get("revises"),
            )
            self.renderer.success(
                f"{'Enabled' if action == 'enable' else 'Disabled'} {label} {saved.get('id')}."
            )
            return
        if action in {"set", "edit"}:
            if len(args) < 4:
                raise ValueError(f"Usage: /{command} set ID title|description|when-to-use|tags|content VALUE")
            field_aliases = {
                "title": "title",
                "description": "description",
                "when-to-use": "when_to_use",
                "when_to_use": "when_to_use",
                "tags": "tags",
                "content": "content",
            }
            field = field_aliases.get(args[2].lower())
            if field is None:
                raise ValueError("Editable field must be title, description, when-to-use, tags, or content.")
            value: Any = " ".join(args[3:]).strip()
            if field == "title" and not value:
                raise ValueError(f"{label.title()} title cannot be empty.")
            if field == "tags":
                value = [part.strip() for part in str(value).split(",") if part.strip()]
            values = {
                "title": item.get("title", ""),
                "description": item.get("description", ""),
                "when_to_use": item.get("when_to_use", ""),
                "tags": list(item.get("tags") or []),
                "content": item.get("content", ""),
            }
            values[field] = value
            saved = save_skill(
                skills_dir=library_dir,
                **values,
                enabled=bool(item.get("enabled", True)),
                existing_path=item.get("file_path"),
                skill_type=item.get("type") or ("protocol" if protocols else "skill"),
                revises=item.get("revises"),
            )
            self.renderer.success(f"Updated {field} for {label} {saved.get('id')}.")
            return
        if action == "accept":
            if not is_skill_draft(item):
                raise ValueError(f"{label.title()} {item['id']} is not a draft.")
            accepted = accept_skill_draft(item, skills_dir=library_dir)
            self.renderer.success(f"Accepted {label} draft as {accepted.get('id')}.")
            return
        if action in {"reject", "delete"}:
            if len(args) != 3 or args[2] != "--confirm":
                raise ValueError(f"Usage: /{command} {action} ID --confirm")
            if action == "reject" and not is_skill_draft(item):
                raise ValueError(
                    f"{label.title()} {item['id']} is not a draft; "
                    f"use `/{command} delete {item['id']} --confirm`."
                )
            delete_skill(item["file_path"])
            self.renderer.success(
                f"{'Rejected draft' if action == 'reject' else 'Deleted'} {label} {item['id']}."
            )
            return
        raise ValueError(f"Usage: /{command} [list|show|create|set|enable|disable|accept|reject|delete]")

    def _cmd_skills(self, args: list[str]) -> None:
        self._manage_skill_library(args, protocols=False)

    def _cmd_protocols(self, args: list[str]) -> None:
        self._manage_skill_library(args, protocols=True)

    def _cmd_definitions(self, args: list[str]) -> None:
        from core.operational_definitions import (
            delete_definition,
            get_definition,
            list_definitions,
            save_definition,
            search_definitions,
        )

        analysis = self.session.snapshot().get("analysis_data", {})
        library_dir = self.settings.get("paths/operational_definitions")
        action = args[0].lower() if args else "list"
        if action in {"list", "ls", "search"}:
            if action == "search":
                if len(args) < 2:
                    raise ValueError("Usage: /definitions search QUERY")
                items = search_definitions(
                    " ".join(args[1:]),
                    analysis_data=analysis,
                    library_dir=library_dir,
                    include_nonaccepted=True,
                )
            else:
                items = list_definitions(
                    analysis_data=analysis,
                    library_dir=library_dir,
                )
            self.renderer.table(
                ["ID", "Term", "Status", "Version", "Definition"],
                [
                    [
                        item.get("id", ""),
                        item.get("term", ""),
                        item.get("status", ""),
                        item.get("version", ""),
                        item.get("definition", ""),
                    ]
                    for item in items
                ],
            )
            return
        if action in {"show", "get"}:
            if len(args) != 2:
                raise ValueError("Usage: /definitions show ID")
            item = get_definition(
                args[1],
                analysis_data=analysis,
                library_dir=library_dir,
            )
            if item is None:
                raise ValueError(f"Operational definition {args[1]!r} was not found.")
            self.renderer.print(json.dumps(item, indent=2, default=str))
            return
        if action == "create":
            if len(args) < 3:
                raise ValueError('Usage: /definitions create "TERM" "DEFINITION"')
            saved = save_definition(
                term=args[1],
                definition=" ".join(args[2:]),
                analysis_data=analysis,
                library_dir=library_dir,
            )
            self.renderer.success(f"Created operational definition {saved['id']}.")
            return
        if len(args) < 2:
            raise ValueError("Usage: /definitions [list|search|show|create|set|status|delete]")
        item = get_definition(
            args[1],
            analysis_data=analysis,
            library_dir=library_dir,
        )
        if item is None:
            raise ValueError(f"Operational definition {args[1]!r} was not found.")
        if action in {"set", "edit"}:
            if len(args) < 4:
                raise ValueError("Usage: /definitions set ID term|definition|aliases|scope|notes VALUE")
            field = args[2].lower().replace("-", "_")
            if field not in {
                "term",
                "definition",
                "aliases",
                "scope",
                "notes",
            }:
                raise ValueError("Editable field must be term, definition, aliases, scope, or notes.")
            values = {
                "term": item.get("term", ""),
                "definition": item.get("definition", ""),
                "definition_id": item.get("id"),
                "aliases": item.get("aliases"),
                "scope": item.get("scope"),
                "status": item.get("status", "accepted"),
                "notes": item.get("notes", ""),
            }
            values[field] = " ".join(args[3:]).strip()
            saved = save_definition(
                **values,
                analysis_data=analysis,
                library_dir=library_dir,
            )
            self.renderer.success(f"Updated operational definition {saved['id']}.")
            return
        if action == "status":
            if len(args) != 3:
                raise ValueError("Usage: /definitions status ID accepted|draft|superseded|disabled")
            status = args[2].strip().lower()
            if status not in {
                "accepted",
                "draft",
                "superseded",
                "disabled",
            }:
                raise ValueError("Definition status must be accepted, draft, superseded, or disabled.")
            saved = save_definition(
                term=item.get("term", ""),
                definition=item.get("definition", ""),
                definition_id=item.get("id"),
                aliases=item.get("aliases"),
                scope=item.get("scope"),
                status=status,
                notes=item.get("notes", ""),
                analysis_data=analysis,
                library_dir=library_dir,
            )
            self.renderer.success(f"Definition {saved['id']} status is {saved['status']}.")
            return
        if action == "delete":
            if len(args) != 3 or args[2] != "--confirm":
                raise ValueError("Usage: /definitions delete ID --confirm")
            if not delete_definition(
                item["id"],
                analysis_data=analysis,
                library_dir=library_dir,
            ):
                raise RuntimeError(f"Could not delete definition {item['id']}.")
            self.renderer.success(f"Deleted operational definition {item['id']}.")
            return
        raise ValueError("Usage: /definitions [list|search|show|create|set|status|delete]")

    def _cmd_tracking_models(self, args: list[str]) -> None:
        from tools.interactive.tracking_model_library import (
            delete_model_card,
            get_model_card,
            list_model_cards,
            update_model_card,
        )

        analysis = self.session.snapshot().get("analysis_data", {})
        action = args[0].lower() if args else "list"
        if action in {"list", "ls"}:
            items = list_model_cards(analysis)
            self.renderer.table(
                [
                    "ID",
                    "Enabled",
                    "Name",
                    "Created",
                    "Description",
                    "Bundle",
                ],
                [
                    [
                        item.get("id", ""),
                        bool(item.get("enabled", True)),
                        item.get("display_name") or item.get("title", ""),
                        item.get("created_at", ""),
                        item.get("short_description") or item.get("description", ""),
                        item.get("bundle_dir", ""),
                    ]
                    for item in items
                ],
            )
            return
        if action in {"show", "get"}:
            if len(args) != 2:
                raise ValueError("Usage: /tracking-models show MODEL_ID")
            card = get_model_card(args[1], analysis)
            if card is None:
                raise ValueError(f"Tracking model {args[1]!r} was not found.")
            self.renderer.print(json.dumps(card, indent=2, default=str))
            return
        if action in {"enable", "disable"}:
            if len(args) != 2:
                raise ValueError(f"Usage: /tracking-models {action} MODEL_ID")
            updated = update_model_card(
                args[1],
                {"enabled": action == "enable"},
                analysis,
            )
            if updated is None:
                raise ValueError(f"Tracking model {args[1]!r} was not found.")
            self.renderer.success(
                f"{'Enabled' if action == 'enable' else 'Disabled'} "
                f"tracking model {updated.get('id') or args[1]}."
            )
            return
        if action in {"set", "edit"}:
            if len(args) < 4:
                raise ValueError(
                    "Usage: /tracking-models set MODEL_ID name|title|description|when-to-use|notes VALUE"
                )
            field_aliases = {
                "name": "display_name",
                "display-name": "display_name",
                "display_name": "display_name",
                "title": "title",
                "description": "description",
                "when-to-use": "when_to_use",
                "when_to_use": "when_to_use",
                "notes": "reuse_notes",
                "reuse-notes": "reuse_notes",
                "reuse_notes": "reuse_notes",
            }
            field = field_aliases.get(args[2].lower())
            if field is None:
                raise ValueError("Editable field must be name, title, description, when-to-use, or notes.")
            value = " ".join(args[3:]).strip()
            if field == "display_name" and not value:
                raise ValueError("Tracking model name cannot be empty.")
            updated = update_model_card(
                args[1],
                {field: value},
                analysis,
            )
            if updated is None:
                raise ValueError(f"Tracking model {args[1]!r} was not found.")
            self.renderer.success(f"Updated {field} for tracking model {updated.get('id') or args[1]}.")
            return
        if action == "delete":
            if len(args) != 3 or args[2] != "--confirm":
                raise ValueError("Usage: /tracking-models delete MODEL_ID --confirm")
            with self._job_lock:
                if self.active_job() is not None:
                    raise RuntimeError(
                        "Wait for or cancel the active GPU job before deleting a tracking-model bundle."
                    )
                card = get_model_card(args[1], analysis)
                if card is None:
                    raise ValueError(f"Tracking model {args[1]!r} was not found.")
                if not delete_model_card(args[1], analysis):
                    raise RuntimeError(
                        "The model registry entry was removed, but its copied "
                        "bundle could not be deleted safely."
                    )
            self.renderer.success(f"Deleted tracking model {card.get('id') or args[1]}.")
            return
        raise ValueError("Usage: /tracking-models [list|show|enable|disable|set|delete]")
