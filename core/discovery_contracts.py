"""Deterministic provenance and artifact contracts for Discovery Mode.

The orchestration loop owns when work runs.  This module owns the narrower
question of which durable protocol or materialized artifact a scientific task
is actually allowed to consume.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from core.derived_artifact_registry import (
    artifact_extra_metadata,
    derived_artifact_is_reusable,
    derived_artifact_reuse_problems,
    get_derived_artifact,
    infer_table_columns,
    list_derived_artifacts,
)


def _text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _json_fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


json_fingerprint = _json_fingerprint


def outcome_restricted_value(value: Any) -> Any:
    """Remove outcome-bearing metadata from a method/design projection.

    This is a structural boundary, not a claim that free-form scientific intent
    or previously accepted methods were independently selected on unseen data.
    """
    excluded = {
        "observation",
        "biological_relevance",
        "data_motivation",
        "evidence",
        "results",
        "result",
        "published_results",
        "published_result_ids",
        "facts",
        "metrics",
        "statistics",
        "table",
        "summary",
        "notes",
        "rationale",
        "verdict",
        "confidence",
        "effect_size",
        "effect_sizes",
        "group_means",
        "p_value",
        "p_values",
        "confidence_interval",
        "confidence_intervals",
        "interpretation",
        "conclusion",
        "conclusions",
        "scientific_outcome",
    }
    if isinstance(value, dict):
        return {
            key: outcome_restricted_value(item)
            for key, item in value.items()
            if str(key).casefold() not in excluded
        }
    if isinstance(value, list):
        return [outcome_restricted_value(item) for item in value]
    return value


def definition_compiler_payload(payload: dict[str, Any], analysis_data: dict[str, Any]) -> dict[str, Any]:
    """Build an explicit method-only view instead of inheriting the general context."""
    from core.agent_context import build_discovery_method_context_prompt
    from core.experiment_design import get_experiment_design

    design = get_experiment_design(analysis_data)
    design_fields = {
        "species",
        "organism",
        "assays",
        "assay",
        "experimental_unit",
        "experimental_units",
        "experimental_factors",
        "factors",
        "groups",
        "conditions",
        "pairing",
        "repeated_measures",
        "sample_sizes",
        "sample_size",
        "sampling_rate",
        "fps",
        "units",
        "apparatus",
        "setup",
        "recording_factors",
        "technical_factors",
        "calibration",
        "subject_count",
        "subjects",
        "sessions",
        "manipulations",
        "timepoints",
        "covariates",
        "within_subject_factors",
        "between_subject_factors",
    }
    safe_design = outcome_restricted_value({k: v for k, v in design.items() if k in design_fields})
    allowed = {
        "statistical_policy",
        "hypotheses",
        "hypothesis_source_artifact_ids",
        "source_artifact_manifests",
        "accepted_definition_library",
        "prior_run_definitions",
        "existing_definitions",
        "definition_recompiles",
        "discovery_state",
    }
    result = outcome_restricted_value({k: v for k, v in payload.items() if k in allowed})
    result["origin_observations"] = [
        {k: observation.get(k) for k in ("id", "artifact_ids", "assay", "domain", "modalities")}
        for observation in payload.get("origin_observations") or []
        if isinstance(observation, dict)
    ]
    for artifact in result.get("source_artifact_manifests") or []:
        # Artifact titles can summarize group effects. Identity, schemas,
        # parameters and accepted protocol primitives suffice for method reuse.
        artifact.pop("title", None)
    context = {
        "experiment_design": safe_design,
        "measurement_metadata": outcome_restricted_value(
            {
                k: analysis_data[k]
                for k in ("video_metadata", "zone_definitions", "object_metadata")
                if analysis_data.get(k)
            }
        ),
    }
    result["compact_agent_context"] = (
        json.dumps(context, sort_keys=True, default=str)
        + "\n"
        + build_discovery_method_context_prompt(analysis_data)
    )
    result["information_policy"] = {
        "observed_outcomes_withheld": True,
        "withheld_design_fields": sorted(set(design) - design_fields),
        "limitation": "Scientific intent and accepted methods may be informed by these data. This projection does not create held-out validation.",
    }
    return result


VISUAL_ARTIFACT_TYPE_MARKERS = (
    "figure",
    "image",
    "overlay",
    "plot",
    "png",
    "render",
    "video",
    "montage",
    "heatmap",
)
DEFINITION_SOURCE_MANIFEST_MAX_ITEMS = 24
DEFINITION_SOURCE_MANIFEST_MAX_BYTES = 48 * 1024
_UNSUPPLIED_DEFINITION_HASH_MARKERS = frozenset(
    {
        "not supplied in payload",
        "not provided in payload",
    }
)


def _definition_hash(value: Any) -> str:
    """Normalize a real definition hash without freezing an LLM placeholder."""

    text = _text(value)
    marker = " ".join(text.casefold().replace("_", " ").replace("-", " ").split())
    return "" if marker in _UNSUPPLIED_DEFINITION_HASH_MARKERS else text


def artifact_type_defaults_to_qa(artifact_type: Any) -> bool:
    """Return whether an artifact type needs a QA verdict before reuse."""
    text = _text(artifact_type).casefold()
    return any(marker in text for marker in VISUAL_ARTIFACT_TYPE_MARKERS)


def _protocol_payload(record: dict[str, Any], *, max_bytes: int = 64 * 1024) -> Any:
    """Load a small protocol JSON declared by an accepted artifact manifest."""

    paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
    artifact_id = _text(record.get("id")).casefold()

    def rank(item: tuple[str, Any]) -> tuple[int, str]:
        _key, raw_path = item
        name = Path(str(raw_path)).name.casefold()
        preferred = int("protocol" in name or artifact_id in name)
        return (-preferred, name)

    for _key, raw_path in sorted(paths.items(), key=rank):
        path = Path(str(raw_path)).expanduser()
        if path.suffix.lower() != ".json":
            continue
        try:
            if not path.is_file() or path.stat().st_size > max_bytes:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        if isinstance(payload, (dict, list)):
            return payload
    return None


def compact_source_artifact(record: dict[str, Any]) -> dict[str, Any]:
    """Return the protocol-relevant part of a registry manifest."""

    manifest = {
        key: record.get(key)
        for key in (
            "id",
            "title",
            "artifact_type",
            "status",
            "scope",
            "depends_on",
            "parameters",
            "columns",
            "qa_status",
            "qa_impact",
            "summary",
            "supersedes",
            "superseded_by",
            "revision",
            "updated_at",
        )
        if record.get(key) not in (None, "", [], {})
    }
    manifest["manifest_fingerprint"] = _json_fingerprint(manifest)
    is_registered_protocol = bool(_protocol_rank(record)[0]) and derived_artifact_is_reusable(
        record, require_qa=False
    )
    protocol = _protocol_payload(record) if is_registered_protocol else None
    if protocol is not None:
        manifest["protocol_payload"] = protocol
        manifest["protocol_payload_fingerprint"] = _json_fingerprint(protocol)
    return manifest


def definition_source_context(
    analysis_data: dict[str, Any],
    hypotheses: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resolve each hypothesis's originating observations to exact manifests."""

    observations_by_id = {
        _text(item.get("id")).casefold(): item
        for item in observations
        if isinstance(item, dict) and _text(item.get("id"))
    }
    hypothesis_sources: dict[str, list[str]] = {}
    source_ids: list[str] = []
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict):
            continue
        hypothesis_id = _text(hypothesis.get("id"))
        if not hypothesis_id:
            continue
        ids: list[str] = []
        for observation_id in hypothesis.get("origin_observation_ids") or []:
            observation = observations_by_id.get(_text(observation_id).casefold())
            if not isinstance(observation, dict):
                continue
            ids.extend(_text(value) for value in observation.get("artifact_ids") or [] if _text(value))
        ids = list(dict.fromkeys(ids))
        hypothesis_sources[hypothesis_id] = ids
        source_ids.extend(ids)

    manifests_by_id = {
        _text(record.get("id")).casefold(): record
        for record in list_derived_artifacts(analysis_data)
        if _text(record.get("id"))
    }
    artifacts: list[dict[str, Any]] = []
    used_bytes = 2
    for artifact_id in dict.fromkeys(source_ids):
        record = manifests_by_id.get(artifact_id.casefold())
        if record is None:
            continue
        manifest = compact_source_artifact(record)
        manifest_bytes = len(json.dumps(manifest, default=str).encode("utf-8")) + 1
        if len(artifacts) >= DEFINITION_SOURCE_MANIFEST_MAX_ITEMS:
            break
        if used_bytes + manifest_bytes > DEFINITION_SOURCE_MANIFEST_MAX_BYTES:
            break
        artifacts.append(manifest)
        used_bytes += manifest_bytes
    return {
        "hypothesis_source_artifact_ids": hypothesis_sources,
        "source_artifact_manifests": artifacts,
    }


def _protocol_rank(record: dict[str, Any]) -> tuple[int, int, str]:
    artifact_id = _text(record.get("id"))
    version_match = re.search(r"(?:^|_)v(\d+)(?:$|_)", artifact_id.casefold())
    version = int(version_match.group(1)) if version_match else 0
    protocol_score = int(
        "protocol"
        in " ".join(
            (
                artifact_id,
                _text(record.get("title")),
                _text(record.get("artifact_type")),
            )
        ).casefold()
    )
    return protocol_score, version, _text(record.get("updated_at"))


def _definition_needs_applicability_preflight(definition: dict[str, Any]) -> bool:
    """Detect rules whose scientific denominator depends on data eligibility."""
    text = " ".join(
        (
            _text(definition.get("term")),
            _text(definition.get("definition")),
            _text(definition.get("rationale")),
        )
    ).casefold()
    markers = (
        "eligible",
        "eligibility",
        "inside mask",
        "within mask",
        "full mask",
        "valid frame",
        "exclude if",
        "minimum coverage",
        "geometry",
    )
    return any(marker in text for marker in markers)


def bind_definition_provenance(
    definitions: list[dict[str, Any]],
    *,
    analysis_data: dict[str, Any],
    hypotheses: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind compiler output to the exact accepted protocol that motivated it."""

    context = definition_source_context(analysis_data, hypotheses, observations)
    allowed_by_hypothesis = {
        _text(key).casefold(): list(value or [])
        for key, value in (context.get("hypothesis_source_artifact_ids") or {}).items()
    }
    records = {
        _text(record.get("id")).casefold(): record
        for record in list_derived_artifacts(analysis_data)
        if _text(record.get("id"))
    }
    known_hypotheses = {
        _text(item.get("id")).casefold()
        for item in hypotheses
        if isinstance(item, dict) and _text(item.get("id"))
    }
    bound: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for raw in definitions:
        definition = dict(raw)
        hypothesis_ids = list(
            dict.fromkeys(
                _text(value)
                for value in definition.get("hypothesis_ids") or []
                if _text(value).casefold() in known_hypotheses
            )
        )
        definition["hypothesis_ids"] = hypothesis_ids
        allowed_ids = list(
            dict.fromkeys(
                artifact_id
                for hypothesis_id in hypothesis_ids
                for artifact_id in allowed_by_hypothesis.get(hypothesis_id.casefold(), [])
            )
        )
        declared_ids = [_text(value) for value in definition.get("source_artifact_ids") or [] if _text(value)]
        allowed_id_by_key = {value.casefold(): value for value in allowed_ids}
        rejected = [value for value in declared_ids if value.casefold() not in allowed_id_by_key]
        if rejected:
            warnings.append(
                {
                    "type": "definition_source_artifact_rejected",
                    "term": _text(definition.get("term")),
                    "artifact_ids": rejected,
                }
            )
        declared_source_ids = list(
            dict.fromkeys(
                allowed_id_by_key[value.casefold()]
                for value in declared_ids
                if value.casefold() in allowed_id_by_key
            )
        )
        context_ids = declared_source_ids or list(dict.fromkeys(allowed_ids))
        definition["source_artifact_ids"] = declared_source_ids
        definition["context_artifact_ids"] = context_ids
        definition["source_artifacts"] = [
            compact_source_artifact(records[value.casefold()])
            for value in context_ids
            if value.casefold() in records
        ]
        exact_reuse = bool(definition.get("exact_protocol_reuse"))
        protocol_candidates = [
            records[value.casefold()]
            for value in declared_source_ids
            if value.casefold() in records
            and derived_artifact_is_reusable(records[value.casefold()], require_qa=False)
            and _protocol_rank(records[value.casefold()])[0]
            and _protocol_payload(records[value.casefold()]) is not None
        ]
        for field in (
            "canonical_protocol_artifact_id",
            "canonical_protocol_payload",
            "canonical_protocol_fingerprint",
        ):
            definition.pop(field, None)
        if protocol_candidates:
            canonical = max(protocol_candidates, key=_protocol_rank)
            payload = _protocol_payload(canonical)
            definition["canonical_protocol_artifact_id"] = canonical["id"]
            definition["canonical_protocol_payload"] = payload
            definition["canonical_protocol_fingerprint"] = _json_fingerprint(payload)
            definition["protocol_binding"] = "exact" if exact_reuse else "primitives"
        else:
            if exact_reuse:
                warnings.append(
                    {
                        "type": "exact_protocol_reuse_unresolved",
                        "term": _text(definition.get("term")),
                        "artifact_ids": declared_source_ids,
                    }
                )
                definition["exact_protocol_reuse"] = False
            definition["protocol_binding"] = ""
        if definition["protocol_binding"] != "exact" and (
            _definition_needs_applicability_preflight(definition)
        ):
            definition["applicability_required"] = True
        bound.append(definition)
    return bound, warnings


def _contract_entry_mapping(value: Any) -> dict[str, Any]:
    """Decode the strict LLM-boundary form of an arbitrary JSON mapping."""

    if isinstance(value, dict):
        return dict(value)
    decoded: dict[str, Any] = {}
    for entry in value if isinstance(value, list) else []:
        if not isinstance(entry, dict):
            continue
        key = _text(entry.get("key"))
        if not key or key in decoded:
            continue
        try:
            decoded[key] = json.loads(str(entry.get("value_json")))
        except (TypeError, ValueError):
            continue
    return decoded


def normalize_artifact_contract(value: Any) -> dict[str, Any]:
    source = dict(value) if isinstance(value, dict) else {}
    artifact_type = _text(source.get("artifact_type"))
    require_qa = source.get("require_qa")
    if not isinstance(require_qa, bool):
        require_qa = artifact_type_defaults_to_qa(artifact_type)
    return {
        "artifact_id": _text(source.get("artifact_id")),
        "resolved_artifact_id": _text(source.get("resolved_artifact_id")),
        "artifact_type": artifact_type,
        "definition_hash": _definition_hash(source.get("definition_hash")),
        "required_columns": list(
            dict.fromkeys(_text(item) for item in source.get("required_columns") or [] if _text(item))
        ),
        "scope": _contract_entry_mapping(
            source.get("scope") if isinstance(source.get("scope"), dict) else source.get("scope_entries")
        ),
        "parameters": _contract_entry_mapping(
            source.get("parameters")
            if isinstance(source.get("parameters"), dict)
            else source.get("parameter_entries")
        ),
        "require_qa": require_qa,
        "strict_artifact_id": bool(source.get("strict_artifact_id", False)),
        "description": _text(source.get("description")),
    }


def _mapping_contains(actual: Any, expected: dict[str, Any]) -> bool:
    if not expected:
        return True
    if not isinstance(actual, dict):
        return False
    return all(actual.get(key) == value for key, value in expected.items())


def _record_columns(record: dict[str, Any]) -> list[str]:
    """Return the registered columns, reading the table header when none were recorded."""

    columns = [str(value) for value in record.get("columns") or [] if str(value)]
    if columns:
        return columns
    return infer_table_columns(record.get("paths"))


def _table_definition_hashes(record: dict[str, Any]) -> set[str]:
    """Recover one constant definition hash from an immutable delimited table.

    Workers sometimes preserve the protocol hash in every feature-table row
    while omitting it from registry metadata.  Reading that explicit column is
    deterministic provenance recovery; merely having a column with that name
    is not enough, and mixed values are deliberately rejected.
    """

    paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
    for raw_path in paths.values():
        path = Path(str(raw_path))
        if path.suffix.casefold() not in {".csv", ".tsv"}:
            continue
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(
                    handle,
                    delimiter="\t" if path.suffix.casefold() == ".tsv" else ",",
                )
                if "definition_hash" not in (reader.fieldnames or []):
                    continue
                values: set[str] = set()
                for row in reader:
                    value = _definition_hash(row.get("definition_hash"))
                    if value:
                        values.add(value)
                    if len(values) > 1:
                        break
        except (OSError, csv.Error, UnicodeError):
            continue
        if len(values) == 1:
            return values
    return set()


def _record_definition_hashes(record: dict[str, Any]) -> set[str]:
    parameters = record.get("parameters") if isinstance(record.get("parameters"), dict) else {}
    try:
        extra = artifact_extra_metadata(record)
    except ValueError:
        return set()
    declared = {
        _definition_hash(record.get("definition_hash")),
        _definition_hash(parameters.get("definition_hash")),
        _definition_hash(extra.get("definition_hash")),
    } - {""}
    if len(declared) > 1:
        return set()
    return declared or _table_definition_hashes(record)


def _record_paths_valid(record: dict[str, Any]) -> tuple[bool, list[str]]:
    paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
    if not paths:
        return False, ["no registered file paths"]
    problems: list[str] = []
    for key, value in paths.items():
        try:
            path = Path(str(value))
            if not path.is_file():
                problems.append(f"{key} is missing ({value})")
            elif path.stat().st_size <= 0:
                problems.append(f"{key} is empty ({value})")
        except OSError as exc:
            problems.append(f"{key} is unreadable ({exc})")
    return not problems, problems


def artifact_record_reuse_issues(
    record: dict[str, Any],
    *,
    definition_hash: str = "",
    require_columns: bool = True,
) -> list[str]:
    """Explain why one registered manifest cannot serve as a reusable input."""

    issues: list[str] = list(derived_artifact_reuse_problems(record))
    paths_ok, path_problems = _record_paths_valid(record)
    if not paths_ok:
        issues.append("registered files invalid: " + ", ".join(path_problems))
    if require_columns and not _record_columns(record):
        issues.append("no columns are recorded and no header could be read")
    if definition_hash and definition_hash not in _record_definition_hashes(record):
        issues.append(f"definition_hash {definition_hash!r} is not recorded")
    return issues


def artifact_contract_mismatch_reasons(analysis_data: dict[str, Any], contract: dict[str, Any]) -> list[str]:
    """Explain why no registered artifact satisfies one logical contract.

    The named artifact is diagnosed field by field when it exists, so a worker
    repairing a partial materialization learns which registry field to fix.
    """

    expected = normalize_artifact_contract(contract)
    requested_id = expected["resolved_artifact_id"] or expected["artifact_id"]
    record = get_derived_artifact(analysis_data, requested_id) if requested_id else None
    if isinstance(record, dict) and _text(record.get("id")).casefold() != _text(requested_id).casefold():
        record = None
    if not isinstance(record, dict):
        same_type = [
            item
            for item in list_derived_artifacts(analysis_data)
            if not expected["artifact_type"] or _text(item.get("artifact_type")) == expected["artifact_type"]
        ]
        detail = (
            f"{len(same_type)} registered artifact(s) of type {expected['artifact_type']!r} "
            "exist and none satisfies the contract"
            if same_type
            else f"no registered artifact has type {expected['artifact_type']!r}"
        )
        if requested_id:
            return [f"no registered artifact is named {requested_id!r}; {detail}"]
        return [detail]
    reasons: list[str] = []
    for problem in derived_artifact_reuse_problems(record, require_qa=expected["require_qa"]):
        reasons.append(f"artifact {record.get('id')!r}: {problem}")
    if expected["artifact_type"] and _text(record.get("artifact_type")) != expected["artifact_type"]:
        reasons.append(
            f"artifact_type is {_text(record.get('artifact_type'))!r}, "
            f"contract requires {expected['artifact_type']!r}"
        )
    for field in ("scope", "parameters"):
        actual = record.get(field) if isinstance(record.get(field), dict) else {}
        mismatched = [
            f"{key}={actual.get(key)!r} (expected {value!r})"
            for key, value in expected[field].items()
            if actual.get(key) != value
        ]
        if mismatched:
            reasons.append(f"{field} mismatch: " + ", ".join(mismatched))
    recorded_columns = _record_columns(record)
    missing_columns = sorted(set(expected["required_columns"]) - set(recorded_columns))
    if missing_columns:
        hint = (
            " (the registry record lists no columns and no header could be read from its files; "
            "pass columns= to register_derived_artifact)"
            if not recorded_columns
            else ""
        )
        reasons.append(f"required columns missing {missing_columns}{hint}")
    if expected["definition_hash"]:
        hashes = _record_definition_hashes(record)
        if expected["definition_hash"] not in hashes:
            reasons.append(
                f"definition_hash {expected['definition_hash']!r} is not recorded "
                f"(recorded: {sorted(hashes) or 'none'})"
            )
    paths_ok, path_problems = _record_paths_valid(record)
    if not paths_ok:
        reasons.append("registered files invalid: " + ", ".join(path_problems))
    return reasons or ["the contract is satisfied by this record"]


def artifact_satisfies_contract(
    analysis_data: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any] | None:
    """Resolve one exact schema/protocol-compatible materialized input."""

    expected = normalize_artifact_contract(contract)
    candidates = list_derived_artifacts(analysis_data)
    requested_id = expected["resolved_artifact_id"] or expected["artifact_id"]
    if requested_id:
        exact = get_derived_artifact(analysis_data, requested_id)
        if isinstance(exact, dict) and _text(exact.get("id")).casefold() != _text(requested_id).casefold():
            exact = None
        if expected["strict_artifact_id"] or expected["resolved_artifact_id"]:
            candidates = [exact] if isinstance(exact, dict) else []
        elif isinstance(exact, dict):
            candidates = [
                exact,
                *[
                    record
                    for record in candidates
                    if _text(record.get("id")).casefold() != _text(exact.get("id")).casefold()
                ],
            ]
    for record in candidates:
        if not derived_artifact_is_reusable(record, require_qa=expected["require_qa"]):
            continue
        if expected["artifact_type"] and _text(record.get("artifact_type")) != expected["artifact_type"]:
            continue
        if not _mapping_contains(record.get("scope") or {}, expected["scope"]):
            continue
        if not _mapping_contains(record.get("parameters") or {}, expected["parameters"]):
            continue
        required_columns = set(expected["required_columns"])
        if not required_columns.issubset(set(_record_columns(record))):
            continue
        if expected["definition_hash"]:
            if expected["definition_hash"] not in _record_definition_hashes(record):
                continue
        paths_valid, _problems = _record_paths_valid(record)
        if not paths_valid:
            continue
        return record
    return None


def resolve_artifact_contract(
    analysis_data: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any] | None:
    """Resolve a logical contract and expose the immutable physical artifact id."""

    return artifact_satisfies_contract(analysis_data, contract)


def missing_artifact_contracts(
    analysis_data: dict[str, Any], contracts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        normalize_artifact_contract(contract)
        for contract in contracts
        if artifact_satisfies_contract(analysis_data, contract) is None
    ]
