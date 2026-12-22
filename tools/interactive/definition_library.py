"""Handle definition-library actions with the review policy of the current experiment."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.types import Command

from core import lab_memory
from core.learning_ledger import decision_authority, record_learning_event, review_policy
from core.message_utils import message_content_text
from core.operational_definitions import (
    BINDING_NOTE,
    _normalize_scope,
    accept_definition,
    binding_definitions_for,
    compact_definition,
    definition_at_version,
    definition_provider,
    delete_definition,
    get_definition,
    is_binding,
    list_definitions,
    normalize_change_type,
    researcher_wants_future_use,
    resolve_library_dir,
    search_definitions,
)


class DefinitionActions:
    """Bind one tool call to its experiment, reuse settings and response channel."""

    def __init__(self, analysis_data: dict, action: str, respond: Callable[..., Command]):
        self.analysis_data = analysis_data
        self.respond = respond
        self.library_dir = resolve_library_dir(self.analysis_data)
        self.analysis_data["operational_definition_library_dir"] = str(self.library_dir)
        self.action = str(action or "").strip().lower()
        self.mode = lab_memory.reuse_mode(self.analysis_data)
        self.unattended = review_policy(self.analysis_data) == "autonomous"
        mode_reason = str(lab_memory.read_lab_state(self.analysis_data).get("mode_reason") or "").strip()
        self.hidden_note = (
            "Library reuse is off for this experiment"
            + (f" ({mode_reason})" if mode_reason else "")
            + ": stored definitions are not offered here. Define the behavior for this study and store it "
            "with action='accept'."
        )
        self.fingerprint = lab_memory.setup_fingerprint(self.analysis_data)

    def _with_fit(self, item: dict[str, Any]) -> dict[str, Any]:
        compact = compact_definition(item)
        warnings = lab_memory.fit_warnings(item, self.fingerprint)
        if warnings:
            compact["fit_warnings"] = warnings
        pinned = lab_memory.pinned_version(self.analysis_data, "definition", str(item.get("id") or ""))
        if pinned is not None:
            compact["pinned_here"] = pinned
        return compact

    def _matching_overrides(self, text: str) -> list[dict[str, Any]]:
        wanted = str(text or "").strip().lower()
        return [
            item
            for item in lab_memory.overrides(self.analysis_data)
            if not wanted
            or wanted in str(item.get("term") or "").lower()
            or str(item.get("term") or "").lower() in wanted
        ]

    def search(self, search_query: str, limit: int) -> Command:
        overrides_here = self._matching_overrides(search_query)
        if self.mode == "off":
            record_learning_event(
                self.analysis_data,
                "definition_search",
                query=str(search_query or ""),
                match_ids=[],
                reuse_mode="off",
            )
            return self.respond(
                {
                    "action": "search",
                    "query": search_query,
                    "reuse_mode": "off",
                    "matches": overrides_here,
                    "note": self.hidden_note,
                }
            )
        declined = lab_memory.declined_ids(self.analysis_data, "definition")
        matches = [
            self._with_fit(item)
            for item in search_definitions(search_query, analysis_data=self.analysis_data, limit=limit)
            if str(item.get("id") or "") not in declined
        ]
        record_learning_event(
            self.analysis_data,
            "definition_search",
            query=str(search_query or ""),
            match_ids=[str(item.get("id") or "") for item in matches if isinstance(item, dict)],
            fit_warning_ids=[str(item.get("id") or "") for item in matches if item.get("fit_warnings")],
        )
        payload = {
            "action": "search",
            "query": search_query,
            "library_dir": str(self.library_dir),
            "matches": overrides_here + matches,
        }
        if declined:
            payload["declined_here"] = sorted(declined)
        return self.respond(payload)

    def list_entries(self) -> Command:
        if self.mode == "off":
            return self.respond(
                {
                    "action": "list",
                    "reuse_mode": "off",
                    "definitions": lab_memory.overrides(self.analysis_data),
                    "note": self.hidden_note,
                }
            )
        payload = {
            "action": "list",
            "library_dir": str(self.library_dir),
            "definitions": [
                self._with_fit(item) for item in list_definitions(analysis_data=self.analysis_data)
            ],
        }
        if lab_memory.overrides(self.analysis_data):
            payload["overrides_here"] = lab_memory.overrides(self.analysis_data)
        return self.respond(payload)

    def use(self, definition_id: str, version: str) -> Command:
        override = lab_memory.get_override(self.analysis_data, definition_id)
        if override:
            lab_memory.pin_item(
                self.analysis_data,
                "definition",
                override["id"],
                override.get("version"),
                term=override.get("term"),
                override=True,
            )
            return self.respond(
                {
                    "action": "use",
                    "definition": override,
                    "instruction": "The researcher's rule for this experiment only. " + BINDING_NOTE,
                }
            )
        if self.mode == "off":
            return self.respond({"error": self.hidden_note, "action": "use"}, status="error")
        item = get_definition(definition_id, analysis_data=self.analysis_data)
        if item is None:
            return self.respond(
                {
                    "error": f"No stored definition with id `{definition_id}`. Search first and pass an id from the results.",
                    "action": "use",
                },
                status="error",
            )
        item_id = str(item.get("id") or "")
        requested = str(version or "").strip().lower()
        redirected_from: dict[str, Any] | None = None
        if not is_binding(item):
            # The researcher's rule for the same behavior takes precedence over
            # an agent rule unless it was declined for this experiment.
            declined_now = lab_memory.declined_ids(self.analysis_data, "definition")
            researcher_rules = [
                rule
                for rule in binding_definitions_for(item, list_definitions(analysis_data=self.analysis_data))
                if str(rule.get("id") or "") not in declined_now
            ]
            if researcher_rules:
                redirected_from = item
                item = researcher_rules[0]
                item_id = str(item.get("id") or "")
                requested = ""
        pinned = lab_memory.pinned_version(self.analysis_data, "definition", item_id)
        if requested == "latest":
            wanted: Any = item.get("version") or 1
        elif requested:
            wanted = requested
        else:
            wanted = pinned or item.get("version") or 1
        chosen = definition_at_version(item, wanted)
        if chosen is None:
            stored = [str(snap.get("version")) for snap in item.get("history") or []] + [
                str(item.get("version") or 1)
            ]
            return self.respond(
                {
                    "error": f"Definition `{item_id}` has no version {wanted}; stored versions: {', '.join(stored)}.",
                    "action": "use",
                },
                status="error",
            )
        lab_memory.clear_decline(self.analysis_data, "definition", item_id)
        lab_memory.pin_item(
            self.analysis_data,
            "definition",
            item_id,
            chosen.get("version") or 1,
            term=chosen.get("term"),
            variant_of=chosen.get("variant_of") or item.get("variant_of"),
            binding=True if is_binding(item) else None,
        )
        warnings = lab_memory.fit_warnings(chosen, self.fingerprint)
        record_learning_event(
            self.analysis_data,
            "definition_reused",
            via="use",
            definition_id=item_id,
            term=str(item.get("term") or ""),
            version=chosen.get("version"),
            latest_version=item.get("version"),
            previously_pinned=pinned,
            provided_by=definition_provider(item),
            variant_of=str(item.get("variant_of") or ""),
            fit_warnings=warnings,
            **({"requested_id": str(redirected_from.get("id") or "")} if redirected_from else {}),
        )
        instruction = (
            BINDING_NOTE
            if is_binding(item)
            else "Apply this definition exactly as written and cite its id and version in the report."
        )
        if redirected_from:
            agent_id = str(redirected_from.get("id") or "")
            instruction = (
                f"You asked for `{agent_id}`, an agent rule. The researcher has given a rule for the same "
                f"behavior, so `{item_id}` is pinned instead. " + instruction + " Only if its scope does not "
                f"cover this setup, decline it (action='decline', definition_id='{item_id}', change_reason=...) "
                "and report the deviation."
            )
        if warnings and not is_binding(item):
            instruction += (
                " Fit check: " + "; ".join(warnings) + ". If the rule does not hold for this study, store a "
                "setup variant (action='accept', change_type='setup_variant', definition_id=..., scope=..., "
                "change_reason=...) or decline it (action='decline', change_reason=...)."
            )
        payload = {
            "action": "use",
            "library_dir": str(self.library_dir),
            "definition": compact_definition(chosen),
            "pinned_version": chosen.get("version") or 1,
            "instruction": instruction,
        }
        if redirected_from:
            payload["requested"] = {
                "id": str(redirected_from.get("id") or ""),
                "provided_by": definition_provider(redirected_from),
                "replaced_by": item_id,
            }
        if warnings:
            payload["fit_warnings"] = warnings
        latest = int(item.get("version") or 1)
        if int(chosen.get("version") or 1) < latest:
            payload["newer_version"] = {
                "version": latest,
                "change_reason": item.get("change_reason") or "",
                "note": (
                    "This experiment stays on its pinned version. Move to the newer one with "
                    "version='latest' only when the user agrees, or, in an unattended run, when the "
                    "correction clearly applies to this study."
                ),
            }
        return self.respond(payload)

    def decline(self, definition_id: str, change_reason: str) -> Command:
        item = get_definition(definition_id, analysis_data=self.analysis_data)
        if item is None:
            return self.respond(
                {
                    "error": f"No stored definition with id `{definition_id}`.",
                    "action": "decline",
                },
                status="error",
            )
        if not str(change_reason or "").strip():
            return self.respond(
                {
                    "error": "Say why this definition does not fit the study in change_reason.",
                    "action": "decline",
                },
                status="error",
            )
        record = lab_memory.decline_item(
            self.analysis_data,
            "definition",
            str(item.get("id") or ""),
            change_reason,
            version=item.get("version"),
            fit_warnings=lab_memory.fit_warnings(item, self.fingerprint),
        )
        return self.respond(
            {
                "action": "decline",
                "declined": record,
                "next": (
                    "Define the rule this study needs and store it with action='accept'; if it adapts the "
                    "declined definition to this setup, use change_type='setup_variant' with its definition_id."
                ),
            }
        )

    def delete(self, definition_id: str) -> Command:
        removed = delete_definition(definition_id, analysis_data=self.analysis_data)
        return self.respond(
            {
                "action": "delete",
                "library_dir": str(self.library_dir),
                "definition_id": definition_id,
                "deleted": bool(removed),
            },
            status="success" if removed else "error",
        )

    def save(
        self,
        *,
        term: str,
        definition: str,
        definition_id: str,
        aliases: Any,
        scope: Any,
        status: str,
        provided_by: str,
        change_reason: str,
        change_type: str,
        messages: list[Any],
    ) -> Command:
        provider = (
            "user" if str(provided_by or "").strip().lower() in {"user", "lab", "researcher"} else "agent"
        )
        kind = normalize_change_type(change_type)
        if kind == "invalid":
            return self.respond(
                {
                    "error": "change_type must be one of: new, correction, setup_variant, override.",
                    "action": self.action,
                },
                status="error",
            )
        saved_for_future_note = ""
        if kind == "override" and provider == "user":
            # An explicit request for future reuse takes precedence over a local override.
            human_text = [
                message_content_text(getattr(message, "content", ""))
                for message in messages
                if getattr(message, "type", "") == "human"
            ]
            if researcher_wants_future_use(definition, change_reason, *human_text):
                kind = "new"
                definition_id = ""
                saved_for_future_note = (
                    "The researcher's words say this rule is for future studies too, so it is saved in the "
                    "shared library as a binding researcher rule (not for this experiment only). It ranks "
                    "above agent rules for the same behaviour in later studies."
                )
        if kind == "override":
            return self._override(
                definition_id=definition_id,
                provider=provider,
                term=term,
                definition=definition,
                scope=scope,
                change_reason=change_reason,
            )
        if provider == "user":
            authority = "user"
        else:
            authority = decision_authority(self.analysis_data) if self.action == "accept" else "agent"
        scope_value = scope
        if kind == "setup_variant":
            scope_value = lab_memory.complete_scope(_normalize_scope(scope), self.fingerprint, force=True)
        elif not definition_id:
            scope_value = lab_memory.complete_scope(
                _normalize_scope(scope), self.fingerprint, text=definition
            )
        saved, outcome, info = accept_definition(
            term=term,
            definition=definition,
            definition_id=definition_id or None,
            aliases=aliases,
            scope=scope_value,
            status=status or "accepted",
            notes=(
                "Accepted under the autonomous review policy, without user confirmation."
                if authority == "policy"
                else ""
            ),
            provided_by=provider,
            change_reason=change_reason,
            change_type=kind,
            allow_similar=self.mode == "off",
            unattended=self.unattended,
            analysis_data=self.analysis_data,
        )
        common = {
            "action": self.action,
            "authority": authority,
            "provided_by": provider,
            "term": str(saved.get("term") or term or ""),
            "change_type": kind or "",
        }
        blocked = {
            "blocked_similar",
            "blocked_revision",
            "blocked_binding",
            "blocked_correction_unattended",
            "blocked_variant",
            "blocked_change_type",
        }
        if outcome in blocked:
            return self._blocked(outcome, info, saved, definition_id, common)
        return self._record_save(outcome, info, saved, common, change_reason, saved_for_future_note)

    def _override(
        self,
        *,
        definition_id: str,
        provider: str,
        term: str,
        definition: str,
        scope: Any,
        change_reason: str,
    ) -> Command:
        if provider != "user":
            return self.respond(
                {
                    "error": (
                        "An override is the researcher's own rule for this experiment only. Store your own "
                        "rule as a setup variant (change_type='setup_variant'), or, for a behavior the "
                        "library does not cover, as a new definition."
                    ),
                    "action": self.action,
                    "outcome": "blocked_change_type",
                },
                status="error",
            )
        base = get_definition(definition_id, analysis_data=self.analysis_data) if definition_id else None
        entry = lab_memory.store_override(
            self.analysis_data,
            term=term or str((base or {}).get("term") or ""),
            definition=definition,
            scope=_normalize_scope(scope),
            replaces=str((base or {}).get("id") or definition_id or ""),
            reason=change_reason,
        )
        return self.respond(
            {
                "action": self.action,
                "outcome": "override",
                "definition": entry,
                "note": "Stored for this experiment only; the shared library is unchanged.",
            }
        )

    def _blocked(
        self,
        outcome: str,
        info: dict,
        saved: dict,
        definition_id: str,
        common: dict,
    ) -> Command:
        record_learning_event(
            self.analysis_data,
            "definition_" + outcome,
            definition_id=str(saved.get("id") or definition_id or ""),
            similar_ids=info.get("similar_ids") or [],
            problem=info.get("problem") or "",
            **common,
        )
        variant_hint = (
            "store a setup variant: action='accept', change_type='setup_variant', "
            "definition_id=<its id>, scope={...this setup...}, change_reason=..."
        )
        if self.unattended:
            revision_guidance = (
                "This would change a shared definition, which needs a person; an unattended run may "
                "not correct it. If this setup needs a different rule, "
                + variant_hint
                + ". If the definition does not fit this study at all, decline it (action='decline', "
                "change_reason=...) first."
            )
        else:
            revision_guidance = (
                "This would change a stored definition. Ask the user which change this is: a "
                "correction for every experiment (change_type='correction'; experiments that used the "
                "earlier version keep it), a variant for this setup only (change_type='setup_variant' "
                "with scope), or an override for this experiment only (change_type='override', "
                "provided_by='user'). Then repeat the call with change_type and change_reason."
            )
        guidance = {
            "blocked_similar": (
                "A similar accepted definition already exists. If it fits this study, reuse it with "
                "action='use'. If this setup needs a different rule, " + variant_hint + ". If it is a "
                "different behavior, store a separate definition with change_reason saying why it is "
                "distinct. If it does not fit this study, decline it (action='decline') with the reason."
            ),
            "blocked_revision": revision_guidance,
            "blocked_correction_unattended": revision_guidance,
            "blocked_binding": (
                "This definition was provided by the user and is binding; only the user can change it. "
                + BINDING_NOTE
                + " If it still cannot be applied, store your own rule as a setup variant with "
                "change_reason, and the report must say so."
            ),
            "blocked_variant": (
                "A setup variant needs definition_id of the original, a scope describing this setup "
                "that differs from the original's, and change_reason. Problem: "
                + str(info.get("problem") or "")
            ),
            "blocked_change_type": "change_type must be one of: new, correction, setup_variant, override.",
        }[outcome]
        payload = {
            "error": guidance,
            "action": self.action,
            "outcome": outcome,
            "existing": (info.get("similar") or ([compact_definition(saved)] if saved else [])),
        }
        return self.respond(payload, status="error")

    def _record_save(
        self,
        outcome: str,
        info: dict,
        saved: dict,
        common: dict,
        change_reason: str,
        saved_for_future_note: str,
    ) -> Command:
        event = {
            "created": "definition_saved",
            "revised": "definition_revised",
            "unchanged": "definition_reused",
            "deviation": "definition_deviation",
            "variant": "definition_variant",
        }[outcome]
        extra_fields: dict[str, Any] = {}
        if outcome == "unchanged":
            extra_fields["via"] = "accept_identical"
        if outcome == "revised":
            extra_fields.update(
                from_version=info.get("from_version"),
                to_version=info.get("to_version"),
                change_reason=str(change_reason or ""),
            )
        if outcome in {"variant", "deviation"} and info.get("variant_of"):
            extra_fields.update(
                variant_of=info.get("variant_of"),
                variant_of_version=info.get("variant_of_version"),
                change_reason=str(change_reason or ""),
            )
        if outcome == "deviation":
            extra_fields.update(
                binding_ids=info.get("binding_ids") or [], change_reason=str(change_reason or "")
            )
        if info.get("similar_ids") and outcome in {"created", "deviation"}:
            extra_fields["similar_ids"] = info.get("similar_ids")
        if info.get("requested_change_type"):
            extra_fields["requested_change_type"] = info.get("requested_change_type")
        if saved_for_future_note:
            extra_fields["requested_change_type"] = "override"
            extra_fields["saved_for_future_studies"] = True
        record_learning_event(
            self.analysis_data,
            event,
            definition_id=str(saved.get("id") or ""),
            version=saved.get("version"),
            status=saved.get("status"),
            **common,
            **extra_fields,
        )
        if saved.get("id"):
            lab_memory.pin_item(
                self.analysis_data,
                "definition",
                str(saved.get("id")),
                saved.get("version") or 1,
                term=saved.get("term"),
                variant_of=saved.get("variant_of"),
                binding=True if is_binding(saved) else None,
            )
        payload = {
            "action": "accept" if self.action == "accept" else "save",
            "outcome": outcome,
            "library_dir": str(self.library_dir),
            "definition": compact_definition(saved),
        }
        if outcome == "deviation":
            payload["note"] = (
                "Stored as your own rule next to a binding user definition. State this deviation "
                "and its reason in the report."
            )
        elif outcome == "created" and info.get("note"):
            payload["note"] = str(info.get("note"))
        elif outcome == "variant":
            payload["note"] = (
                f"Stored as a setup variant of `{info.get('variant_of')}` (v{info.get('variant_of_version')}); "
                "the original is unchanged. Cite the variant's id and version in the report."
            )
        if saved_for_future_note:
            payload["note"] = (saved_for_future_note + " " + str(payload.get("note") or "")).strip()
        return self.respond(payload)
