"""Construct PaintPoint requests for landmarks, silhouettes and bounding boxes."""

from __future__ import annotations

VISUAL_LANDMARK_PROMPT_PREFIX = (
    "Act as an expert visual landmark and part labeler. The subject or object may "
    "appear in any orientation, and the image/crop may be rotated or flipped. Use "
    "visible shape, structure, pose, geometry, texture, and landmarks to locate the "
    "requested part; do not rely on image-left/image-right assumptions. "
)


class PromptMixin:
    @staticmethod
    def _clean_target(target: str) -> str:
        text = str(target or "").strip()
        lower = text.lower()
        for prefix in ("point to the ", "point to ", "locate the ", "locate ", "mark the ", "mark "):
            if lower.startswith(prefix):
                text = text[len(prefix) :].strip()
                break
        return text.rstrip(".") or "the target"

    @staticmethod
    def _manual_example_visual_prompt(panel_count: int) -> str:
        panel_count = max(1, int(panel_count))
        panel_lines = "\n".join(
            f"Panel P{idx:02d}: place matching colored dots only where the corresponding example-marked locations are visible; omit uncertain or hidden points."
            for idx in range(1, panel_count + 1)
        )
        return (
            "Manual example panels are prepended above the target panels. Each manual example has three adjacent panels: "
            "a clean input crop, the same crop with desired dots overlaid, and the desired green-screen output for that same crop. "
            "The overlaid crop is the visual definition of what each colored dot means. For each target panel below, match the "
            "visual structures shown by the example dots and place the corresponding dots at the same kind of locations, using "
            "the same colors and number of dots. Do not copy example coordinates. If a corresponding location is hidden, outside "
            "the panel, or not confidently matchable, omit that dot. Return the same canvas edited so the entire canvas is solid "
            "green RGB(0,255,0), except for small solid filled colored circles about 10 pixels in diameter. Keep exact panel "
            "positions; do not shift, resize, crop, redraw, label, outline, or rearrange panels. The colored dots must be the "
            "only non-green pixels in target panels. Only target panels are parsed for coordinates.\n"
            + panel_lines
        )

    @staticmethod
    def _hybrid_region_instruction(target: str, region_mode: str = "landmark") -> str:
        if str(region_mode).strip().lower() == "full_target":
            return (
                "one tight solid white mask covering the complete visible silhouette "
                f"of {target}, including all visible parts that belong to that target; "
                "exclude neighboring objects, animals, shadows, reflections, mounts or "
                "background unless they are explicitly part of the requested target"
            )
        return (
            "one tight solid white mask covering only the smallest coherent visible "
            "anatomical part, object part, or local visual region needed to determine "
            f"{target}; include enough of the supporting structure to locate that "
            "point exactly, but exclude unrelated anatomy, objects, shadows, and "
            "background. For a landmark on a limb or tail, mask only its local "
            "supporting part, not the torso, whole limb, or full tail"
        )

    def _build_hybrid_prompt(
        self,
        target: str,
        panel_count: int,
        *,
        refinement: bool,
        region_mode: str = "landmark",
        region_target: str | None = None,
        input_layout: str = "montage",
    ) -> str:
        stage = (
            "final refinement on close raw-frame crops selected from the coarse target region"
            if refinement
            else "coarse grounding on separate subject/object crops"
        )
        region = self._hybrid_region_instruction(
            region_target or target,
            region_mode,
        )
        visible_target = region_target or target
        full_target = str(region_mode).strip().lower() == "full_target"
        point_relation = (
            "The red dot is an internal association marker and must lie strictly "
            "inside the white mask, away from its boundary. "
            if full_target
            else "The point may lie on the mask boundary or immediately adjacent "
            "when the requested landmark is at a silhouette edge. "
        )
        refinement_context = (
            "This crop comes from a valid coarse localization in the original "
            "image. Global relational words such as left, right, upper, lower, "
            "nearest, or beside identify the target in the original image; do not "
            "require that relation to remain visible in this close crop. Refine "
            "the clearly visible selected target. "
            if refinement
            else ""
        )
        single_image = str(input_layout).strip().lower() == "single_image"
        if single_image:
            stage = (
                "final refinement on one close raw-frame crop selected from the coarse target region"
                if refinement
                else "coarse grounding on the source image"
            )
            return (
                VISUAL_LANDMARK_PROMPT_PREFIX
                + f"Advanced PaintPoint hybrid {stage}. The input is one source "
                f"image. {refinement_context}If {visible_target} is clearly visible, return "
                f"{region}. On that same region, place one small solid red "
                f"RGB(255,0,0) dot at {target}. "
                "The mask and point must refer to the same visible structure. "
                + point_relation
                + "If the target cannot be "
                "identified, return a solid black image instead of guessing. Preserve "
                "the input dimensions, aspect ratio, and geometry. Make the entire "
                "output solid black RGB(0,0,0) except for the requested solid white "
                "RGB(255,255,255) mask and red dot. A red dot may overwrite a small "
                "part of its white mask. Do not add text, labels, boxes, outlines, "
                "lines, arrows, or other colors. Do not shift, resize, crop, redraw, "
                "or rearrange the source image."
            )
        panel_navigation = (
            f"The input contains exactly {int(panel_count)} visibly labeled panels, "
            f"P01 through P{int(panel_count):02d}, in row-major order. The labels and "
            "dark panel borders are navigation aids only; do not reproduce them in "
            "the output. " + refinement_context
            if refinement
            else ""
        )
        output_geometry = (
            "Preserve the input aspect ratio, panel grid, and relative panel positions "
            "in the output, but make the entire output solid black RGB(0,0,0) except for "
            if refinement
            else "Preserve the source positions and make the entire output solid black RGB(0,0,0) except for "
        )
        return (
            VISUAL_LANDMARK_PROMPT_PREFIX + f"Advanced PaintPoint hybrid {stage}. The image is a montage of "
            f"{int(panel_count)} independent panels. " + panel_navigation + "In every real panel where the "
            f"target ({visible_target}) is clearly visible, return {region}. On that "
            "same region, place "
            f"one small solid red RGB(255,0,0) dot at {target}. The mask and point "
            "must refer to the same visible structure. "
            + point_relation
            + "If the target cannot be identified, leave that panel "
            "black instead of guessing. "
            + output_geometry
            + "the requested solid white RGB(255,255,255) masks and red dots. A red dot "
            "may overwrite a small part of its white mask. Do not add text, labels, "
            "boxes, outlines, lines, arrows, or other colors. Do not shift, resize, "
            "crop, redraw, or rearrange panels.\n"
            + "\n".join(
                f"Panel P{idx:02d}: return one white target-region mask and one red point at {target}, or leave the panel black."
                for idx in range(1, int(panel_count) + 1)
            )
        )

    def _build_hybrid_unordered_prompt(
        self,
        targets: list[str],
        panel_count: int,
        *,
        refinement: bool,
        group_name: str,
    ) -> str:
        """Request one jointly decoded set of distinct interchangeable landmarks."""
        count = max(2, len(targets))
        stage = (
            "final refinement on close raw-frame crops selected from the coarse group region"
            if refinement
            else "coarse grounding on separate subject/object crops"
        )
        descriptions = "\n".join(
            f"- requested member {index + 1}: {target}" for index, target in enumerate(targets)
        )
        panel_lines = "\n".join(
            f"Panel P{index:02d}: return {count} distinct white-mask/red-point pairs when all members are visible; otherwise return only the visible distinct members."
            for index in range(1, int(panel_count) + 1)
        )
        panel_navigation = (
            f"The input contains exactly {int(panel_count)} visibly labeled panels, "
            f"P01 through P{int(panel_count):02d}, in row-major order. The labels and "
            "dark panel borders are navigation aids only; do not reproduce them in "
            "the output. "
            if refinement
            else ""
        )
        output_geometry = (
            "Preserve the input aspect ratio, panel grid, and relative panel positions "
            "in the output, but make the entire output solid black RGB(0,0,0) except for "
            if refinement
            else "Preserve the source positions and make the entire output solid black RGB(0,0,0) except for "
        )
        return (
            VISUAL_LANDMARK_PROMPT_PREFIX + f"Advanced PaintPoint hybrid {stage}. The image is a montage of "
            f"{int(panel_count)} independent panels. " + panel_navigation + "Ground the unordered landmark "
            f"group {group_name!r} as a SET of {count} distinct interchangeable "
            "visible instances. The member descriptions below name requested output "
            "slots, but do not use left/right, numbering, prompt order, image position, "
            "or apparent prominence to assign identity. Instead, locate distinct "
            "physical instances matching the shared anatomical/object-part concept.\n"
            + descriptions
            + "\nFor every visible instance, return one separate tight solid white "
            "RGB(255,255,255) mask covering only the smallest coherent local region "
            "needed to identify it, and place one small solid red RGB(255,0,0) dot "
            "at the requested landmark on that same region. Never place two dots or "
            "two masks on the same physical structure. Each red dot must link to a "
            "different white mask component. If fewer than the requested number are "
            "clearly visible, return only the visible distinct instances instead of "
            "duplicating or guessing; if the group is not visible, leave that panel black. "
            + output_geometry
            + "the requested white masks and red dots. Do not add text, labels, boxes, "
            "outlines, lines, arrows, or other colors. Do not shift, resize, crop, "
            "redraw, or rearrange panels.\n" + panel_lines
        )

    def _build_coarse_prompt(
        self,
        assignments: list[tuple[str, tuple[str, tuple[int, int, int], float]]],
        panel_count: int,
    ) -> str:
        lines = []
        for target, (color_name, rgb, _hue) in assignments:
            r, g, b = rgb
            lines.append(
                f"- one {color_name} RGB({r},{g},{b}) dot at {target}, only if that target is clearly visible; "
                f"draw no {color_name} dot for that target if it is not visible"
            )
        panel_lines = "\n".join(
            f"Panel P{idx:02d}: add each requested dot only when its target is clearly visible; draw no dot for any target that is not visible or outside this panel."
            for idx in range(1, int(panel_count) + 1)
        )
        return (
            VISUAL_LANDMARK_PROMPT_PREFIX
            + "Advanced PaintPoint coarse pass. This image is a montage of separate numbered subject/object crops or frames. "
            "Use the local visual evidence in each panel and the target descriptions below; do not assume a specific species, object class, or image-left/right identity. "
            "First locate each requested target only when it is clearly visible in a real panel. If a requested target is not visible, outside the panel, occluded, or not confidently identifiable, draw no dot for that target. "
            "Then edit the output so the ENTIRE canvas is solid green (RGB 0,255,0), "
            f"EXCEPT for up to {int(panel_count) * len(assignments)} small bright solid-filled colored circles, approximately 10 pixels in diameter. "
            f"In EACH of the {int(panel_count)} panels P01 through P{int(panel_count):02d}, place at most one dot per requested target:\n"
            f"{chr(10).join(lines)}\n"
            "Use the exact color for each target. Keep exact panel positions; do not shift, resize, redraw, or rearrange panels. "
            "The colored dots must be the ONLY non-green pixels. Do not draw outlines, text, numbers, labels, arrows, masks, borders, or any other colors.\n"
            + panel_lines
        )

    def _build_segmentation_prompt(self, target: str, panel_count: int, expected_count: int) -> str:
        count = max(1, int(expected_count))
        object_word = "object/subject" if count == 1 else "objects/subjects"
        return (
            VISUAL_LANDMARK_PROMPT_PREFIX
            + "Advanced PaintPoint silhouette segmentation montage. This image is a montage of separate numbered frames. "
            f"In each real panel, locate up to {count} clearly visible {object_word} matching: {target}. "
            "For every clearly matching instance, segment the complete visible silhouette, including all visible attached parts, appendages, tools, tails, limbs, edges, and tips that belong to that same instance. "
            "If no matching object/subject is clearly visible in a panel, leave that panel entirely black with no white mask. "
            "Exclude shadows, reflections, labels, panel text, arena marks, borders, background, and neighboring non-target objects. "
            f"Then edit the output so the ENTIRE canvas is solid black RGB(0,0,0), EXCEPT for up to {int(panel_count) * count} solid filled white RGB(255,255,255) silhouette mask(s). "
            "Keep exact panel positions; do not shift, resize, redraw, or rearrange panels. "
            "Do not draw outlines, text, numbers, labels, boxes, dots, arrows, or any other colors.\n"
            + "\n".join(
                f"Panel P{idx:02d}: fill up to {count} complete visible white silhouette mask(s) for {target}; if there is no matching visible object, leave that panel entirely black."
                for idx in range(1, int(panel_count) + 1)
            )
        )

    def _build_bbox_prompt(self, target: str, panel_count: int, expected_count: int) -> str:
        count = max(1, int(expected_count))
        object_word = "object/subject" if count == 1 else "objects/subjects"
        return (
            VISUAL_LANDMARK_PROMPT_PREFIX
            + "PaintPoint direct bbox localization montage. This image is a montage of separate numbered frames. "
            f"In each real panel, locate up to {count} clearly visible {object_word} matching: {target}. "
            "For every clearly matching instance, return a tight bounding box around the complete visible silhouette, including all visible attached parts, "
            "appendages, tools, tails, limbs, edges, and tips that belong to that same instance. "
            'If no matching object/subject is clearly visible in a panel, return an empty objects array for that panel: "objects": []. '
            "Exclude shadows, reflections, labels, panel text, arena marks, borders, background, and neighboring non-target objects. "
            "Return only JSON. Do not include markdown, comments, explanations, masks, dots, or image edits. "
            'Use this exact schema: {"panels":[{"panel":"P01","objects":[{"box_2d":[ymin,xmin,ymax,xmax]}]},{"panel":"P02","objects":[]}]}. '
            "Coordinates in box_2d must be normalized integers from 0 to 1000 relative to the entire input montage image, not relative to a panel.\n"
            + "\n".join(
                f'Panel P{idx:02d}: return up to {count} box_2d value(s) for clearly visible {target}; if none is visible, return "objects": [] for this panel.'
                for idx in range(1, int(panel_count) + 1)
            )
        )
