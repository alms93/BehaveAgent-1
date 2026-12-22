---
title: Define Operational Behavior With User Confirmation
description: Use whenever behavioral analysis requires an operational definition for a behavior, event, zone rule, thresholded state, or assay-specific term such as freezing, object investigation, arm entry, zone entry, immobility, contact, interaction, approach, revisit, exploration, or spatial strategy. First search the accepted operational definition library; if no suitable definition exists, propose a computable data-grounded definition and require user confirmation before final metrics.
when_to_use: Use before computing metrics for any behavior, event, state, or any assay behavior term whose definition could change the result.
tags: operational-definition, behavior, thresholds, analysis, memory
enabled: true
---
# Define Operational Behavior

Before computing metrics, make the behavioral term operational and reusable.

## Procedure
1. **Search first:** call `operational_definition_library` with `action="search"` for the term and aliases.
2. **Reuse accepted matches:** if a suitable accepted definition matches the current assay, species, primary data, and analysis goal, state the exact definition and use it consistently.
3. **Inspect primary data when no match fits:** check available tracking labels, fps, zones, masks, objects, arena geometry, segmentation, and representative frames before proposing a new definition.
4. **Propose a computable definition:** include required inputs, frame logic, bout logic, thresholds or calibration needs, exclusions, and visual QA checks. Do not invent thresholds silently.
5. **Ask the user to confirm or revise:** do not compute final metrics until the user accepts the operational definition, unless an accepted matching library definition was reused.
6. **Save confirmed definitions:** after user confirmation, call `operational_definition_library` with `action="accept"` and store a clear 1-2 sentence definition plus useful aliases and scope.
7. **Report provenance:** in downstream results, name whether the definition came from the library or was newly confirmed in this run.

## Rules
- Store reusable definitions globally; do not store experiment-specific raw data in the operational definition library.
- If the available data cannot support the requested behavior, say what primary data is missing and stop before metrics.
- If a new definition conflicts with an existing accepted entry, ask whether to update/supersede the old entry or keep both with narrower scope.
- Prefer conservative definitions for ambiguous behavior. Mark borderline frames for visual QA when thresholds or posture/orientation rules matter.
