"""UI-neutral registration of videos and data files in experiment state."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core import state_store
from core.experiments import ExperimentManager

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
DOCUMENT_EXTENSIONS = (".pdf", ".txt", ".md", ".markdown", ".rst")
TEXT_DATA_EXTENSIONS = (".csv", ".tsv", ".json", ".yaml", ".yml", ".xml")
ARRAY_DATA_EXTENSIONS = (".npy", ".npz")
SCIENTIFIC_BINARY_EXTENSIONS = (".set", ".fdt")
VIDEO_SUFFIXES = set(VIDEO_EXTENSIONS)
IMAGE_SUFFIXES = set(IMAGE_EXTENSIONS)
SCIENTIFIC_BINARY_SUFFIXES = set(SCIENTIFIC_BINARY_EXTENSIONS)
GALLERY_DATA_SUFFIXES = frozenset(
    DOCUMENT_EXTENSIONS + TEXT_DATA_EXTENSIONS + ARRAY_DATA_EXTENSIONS + IMAGE_EXTENSIONS
)

_MENTION_PATTERN = re.compile(r'@"([^"]+)"|@([^\s]+)', flags=re.IGNORECASE)


def extract_experiment_mentions(message: str) -> list[str]:
    """Return deduplicated raw ``@`` references from a chat message."""
    if not isinstance(message, str) or "@" not in message:
        return []
    mentions: list[str] = []
    seen: set[str] = set()
    for quoted, plain in _MENTION_PATTERN.findall(message):
        mention = str(quoted or plain).strip()
        key = mention.casefold()
        if mention and key not in seen:
            seen.add(key)
            mentions.append(mention)
    return mentions


def experiment_mention_inventory(
    analysis_data: dict[str, Any],
    *,
    experiment_root: str | os.PathLike[str] | None,
    search_roots: Iterable[str | os.PathLike[str]] = (),
) -> dict[str, str]:
    """List paths available to frontend ``@`` completion.

    Paths inside the active experiment are represented relative to its root.
    Registered paths outside that root retain their basename, matching the
    existing GUI mention syntax.
    """
    choices: dict[str, str] = {}
    seen: set[str] = set()

    def add(name: str, path: Path) -> None:
        cleaned = str(name or "").strip()
        key = cleaned.casefold()
        if not cleaned or key in seen:
            return
        seen.add(key)
        if path.is_dir():
            kind = "folder"
        elif is_video_path(path):
            kind = "video"
        else:
            kind = data_file_kind(path)
        choices[cleaned] = kind.replace("_", " ")

    root = Path(experiment_root).expanduser().resolve() if experiment_root is not None else None
    if root is not None and root.exists():
        for path in sorted(root.rglob("*")):
            try:
                add(str(path.relative_to(root)), path)
            except (OSError, ValueError):
                continue

    registered_paths: list[str] = []
    videos = (analysis_data.get("video_metadata") or {}).get("videos") or {}
    if isinstance(videos, dict):
        for item in videos.values():
            if isinstance(item, dict) and item.get("path"):
                registered_paths.append(str(item["path"]))
    context = analysis_data.get("analysis_context") or {}
    if isinstance(context, dict):
        for item in context.get("data_files") or []:
            if isinstance(item, dict) and item.get("path"):
                registered_paths.append(str(item["path"]))
    for raw_path in registered_paths:
        path = Path(raw_path).expanduser()
        if path.exists():
            add(path.name, path)

    media_suffixes = VIDEO_SUFFIXES | IMAGE_SUFFIXES
    for raw_root in search_roots:
        folder = Path(raw_root).expanduser()
        if not folder.is_dir():
            continue
        try:
            children = sorted(folder.iterdir())
        except OSError:
            continue
        for path in children:
            if path.is_file() and path.suffix.lower() in media_suffixes:
                add(path.name, path)
    return choices


def resolve_experiment_mentions(
    message: str,
    analysis_data: dict[str, Any],
    *,
    experiment_root: str | os.PathLike[str] | None,
    search_roots: Iterable[str | os.PathLike[str]] = (),
) -> list[str]:
    """Resolve chat ``@`` references to existing absolute experiment paths."""
    mentions = extract_experiment_mentions(message)
    if not mentions:
        return []

    root = Path(experiment_root).expanduser().resolve() if experiment_root is not None else None
    known_paths: list[Path] = []
    videos = (analysis_data.get("video_metadata") or {}).get("videos") or {}
    if isinstance(videos, dict):
        for item in videos.values():
            if isinstance(item, dict) and item.get("path"):
                known_paths.append(Path(str(item["path"])).expanduser())
    context = analysis_data.get("analysis_context") or {}
    if isinstance(context, dict):
        for item in context.get("data_files") or []:
            if isinstance(item, dict) and item.get("path"):
                known_paths.append(Path(str(item["path"])).expanduser())

    roots = [Path(value).expanduser() for value in search_roots]
    resolved: list[str] = []
    seen: set[str] = set()
    for mention in mentions:
        candidate = Path(mention).expanduser()
        found: Path | None = candidate if candidate.exists() else None
        basename = candidate.name.casefold()
        if found is None:
            for path in known_paths:
                if path.name.casefold() == basename and path.exists():
                    found = path
                    break
        if found is None and root is not None:
            relative = root / mention
            if relative.exists():
                found = relative
            elif root.exists():
                for path in root.rglob("*"):
                    if path.name.casefold() == basename:
                        found = path
                        break
        if found is None:
            for folder in roots:
                path = folder / candidate.name
                if path.exists():
                    found = path
                    break
        if found is None:
            continue
        absolute = str(found.resolve())
        key = absolute.casefold()
        if key not in seen:
            seen.add(key)
            resolved.append(absolute)
    return resolved


def prompt_with_experiment_mentions(
    message: str,
    resolved_paths: Iterable[str | os.PathLike[str]],
) -> str:
    """Add an explicit path directive while preserving the user's message."""
    paths = [str(Path(path).expanduser().resolve()) for path in resolved_paths]
    if not paths:
        return str(message)
    if len(paths) == 1:
        return f"[Use this specific experiment path for the request: {paths[0]}]\n{message}"
    bullet_paths = "\n".join(f"- {path}" for path in paths)
    return f"[Use these specific experiment paths for the request]\n{bullet_paths}\n\n{message}"


def is_video_path(path: str | os.PathLike[str]) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


_VIDEO_SUFFIX_RUN = re.compile(
    r"^(?P<stem>.*?)(?:\.+(?P<ext>mp4|avi|mov|mkv|webm))+\.*$",
    re.IGNORECASE,
)
_TRAILING_JUNK = " ,;:)]}>\"'`"


def clean_video_ref(value: Any) -> str:
    """Strip quoting and repair doubled or trailing video extensions.

    ``"'S2_M01.mp4'"``, ``S2_M01..mp4``, ``S2_M01.mp4.mp4`` and ``S2_M01.mp4.``
    all become ``S2_M01.mp4``. Directory parts are kept.
    """
    text = str(value or "").strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"`":
        text = text[1:-1].strip()
    if text.lower().startswith("file://"):
        text = text[7:]
    head, sep, name = text.rpartition("/")
    stripped = name.rstrip(_TRAILING_JUNK)
    if stripped != name and _VIDEO_SUFFIX_RUN.match(stripped):
        name = stripped
    match = _VIDEO_SUFFIX_RUN.match(name)
    if match and match.group("stem"):
        name = f"{match.group('stem')}.{match.group('ext')}"
    return f"{head}{sep}{name}"


def _strip_video_suffix(name: str) -> str:
    match = _VIDEO_SUFFIX_RUN.match(name)
    return match.group("stem") if match and match.group("stem") else name


def video_name_tokens(name: Any) -> list[str]:
    """Lower-case name tokens without the video extension (``S6_M01.mp4`` -> s6, m01)."""
    stem = _strip_video_suffix(Path(str(name)).name.lower())
    return [token for token in re.split(r"[^a-z0-9]+", stem) if token]


def _contains_token_run(tokens: list[str], run: list[str]) -> bool:
    size = len(run)
    return size > 0 and any(tokens[i : i + size] == run for i in range(len(tokens) - size + 1))


def video_reference_roots(analysis_data: dict[str, Any] | None) -> list[str]:
    """Folders a relative video reference may be written against."""
    data = analysis_data if isinstance(analysis_data, dict) else {}
    metadata = data.get("video_metadata")
    folder = metadata.get("videos_folder") if isinstance(metadata, dict) else None
    values: list[Any] = [
        data.get("experiment_root"),
        data.get("working_directory"),
        folder,
        str(Path(str(folder)).expanduser().parent) if folder else None,
    ]
    try:
        values.append(os.getcwd())
    except OSError:
        pass
    roots: list[str] = []
    for value in values:
        if value and str(value) not in roots:
            roots.append(str(value))
    return roots


def match_video_reference(
    video_ref: Any,
    candidates: Iterable[Any],
    *,
    roots: Iterable[Any] = (),
    aliases: dict[str, Iterable[Any]] | None = None,
) -> str:
    """Match one reference to exactly one of ``candidates``.

    Tried in order, first for the reference as written and then with quoting
    and doubled extensions repaired: the same file (absolute, or relative to
    one of ``roots``, symlinks resolved), the same file name, the same stem,
    and last a unique run of name tokens (``M01`` -> ``S6_M01.mp4``; the run
    needs a token with a digit or at least two tokens). Matching ignores case.
    Raises FileNotFoundError when nothing matches and ValueError when several
    candidates match equally well.
    """
    pool = list(dict.fromkeys(str(item) for item in candidates if item))

    def real(value: Any) -> str:
        try:
            return os.path.realpath(os.path.expanduser(str(value)))
        except (OSError, ValueError):
            return str(value)

    real_of = {item: real(item) for item in pool}
    names_of: dict[str, set[str]] = {}
    for item in pool:
        names = {Path(item).name.lower()}
        for alias in (aliases or {}).get(item, ()) or ():
            if alias:
                names.add(Path(str(alias)).name.lower())
        names_of[item] = names
    variants: list[str] = []
    for variant in (str(video_ref or "").strip(), clean_video_ref(video_ref)):
        if variant and variant not in variants:
            variants.append(variant)
    if not variants:
        raise FileNotFoundError("Empty video reference.")
    root_list = [str(root) for root in roots if root]

    def pick(hits: list[str], how: str) -> str | None:
        unique: dict[str, str] = {}
        for hit in hits:
            unique.setdefault(real_of[hit], hit)
        if len(unique) == 1:
            return next(iter(unique.values()))
        if len(unique) > 1:
            raise ValueError(
                f"Video reference {str(video_ref)!r} is ambiguous ({how}). "
                f"Matches: {sorted(Path(hit).name for hit in unique.values())[:20]}"
            )
        return None

    for variant in variants:
        ref = Path(variant).expanduser()
        bases = [ref] if ref.is_absolute() else [Path(root).expanduser() / ref for root in root_list]
        targets: set[str] = set()
        for base in bases:
            targets.add(os.path.normpath(str(base)))
            targets.add(real(base))
        hit = pick(
            [item for item in pool if os.path.normpath(item) in targets or real_of[item] in targets],
            "same file",
        )
        if hit:
            return hit
        name = ref.name.lower()
        hit = pick([item for item in pool if name in names_of[item]], "same file name")
        if hit:
            return hit
        stem = _strip_video_suffix(name)
        hit = pick(
            [item for item in pool if stem in {_strip_video_suffix(n) for n in names_of[item]}],
            "same name without extension",
        )
        if hit:
            return hit
    for variant in variants:
        run = video_name_tokens(variant)
        if not run or (len(run) < 2 and not any(ch.isdigit() for ch in run[0])):
            continue
        hit = pick(
            [
                item
                for item in pool
                if any(_contains_token_run(video_name_tokens(n), run) for n in names_of[item])
            ],
            "partial name",
        )
        if hit:
            return hit
    raise FileNotFoundError(
        f"Video reference {str(video_ref)!r} matches none of: {sorted(Path(item).name for item in pool)[:20]}"
    )


def resolve_video_reference(
    analysis_data: dict[str, Any] | None,
    video_ref: str | os.PathLike[str] | None = None,
) -> str:
    """Resolve one video through the canonical experiment inventory.

    Public callers may pass an absolute path, a relative path, a basename, a
    stem, or nothing (meaning the active video).  Resolution is deliberately
    exact and ambiguity-aware: it never picks the first recursive/fuzzy match.
    """
    data = analysis_data if isinstance(analysis_data, dict) else {}

    def valid_path(value: Any) -> str | None:
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            return None
        try:
            candidate = Path(value).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        if candidate.is_file() and candidate.suffix.lower() in VIDEO_SUFFIXES:
            return str(candidate)
        return None

    active_values = [
        data.get("active_video_path"),
        data.get("video_path"),
        data.get("source_video_path"),
    ]
    ref_path = Path(str(video_ref)).expanduser() if video_ref is not None else None
    direct_absolute = valid_path(ref_path) if ref_path is not None and ref_path.is_absolute() else None

    aliases_by_path: dict[str, set[str]] = {}

    def add(value: Any, *names: Any) -> None:
        path = valid_path(value)
        if not path:
            return
        aliases = aliases_by_path.setdefault(path, set())
        aliases.add(Path(path).name.lower())
        for name in names:
            if name:
                aliases.add(Path(str(name)).name.lower())

    for value in active_values:
        add(value)

    video_metadata = data.get("video_metadata") or {}
    videos = video_metadata.get("videos") if isinstance(video_metadata, dict) else {}
    if isinstance(videos, dict):
        for name, entry in videos.items():
            path = entry.get("path") if isinstance(entry, dict) else None
            add(path, name)

    inventory = data.get("video_inventory") or {}
    inventory_videos = inventory.get("videos") if isinstance(inventory, dict) else {}
    valid_inventory_paths: set[str] = set()
    if isinstance(inventory_videos, dict):
        for name, entry in inventory_videos.items():
            path = entry.get("path") if isinstance(entry, dict) else None
            if resolved_path := valid_path(path):
                valid_inventory_paths.add(resolved_path)
            add(path, name)

    unique_paths = sorted(aliases_by_path)
    if direct_absolute:
        # Once an experiment has a canonical source-video inventory, an
        # arbitrary existing movie must not bypass it merely by being supplied
        # as an absolute path.  This is how rendered tracking/segmentation
        # overlays used to become accidental analysis inputs.  A new absolute
        # path remains usable in an otherwise unbound state (for upload/import
        # flows), while active and registered source videos remain exact.
        if not unique_paths or direct_absolute in aliases_by_path:
            return direct_absolute
        raise FileNotFoundError(
            f"Video path {str(video_ref)!r} is not a registered source video for "
            "the active experiment. Select/import it before analysis. "
            f"Known source videos: {[Path(path).name for path in unique_paths[:20]]}"
        )
    if video_ref is None or not str(video_ref).strip():
        for value in active_values:
            if path := valid_path(value):
                return path
        # The current inventory is authoritative when no explicit/active video
        # was supplied.  Metadata may also contain derived preview videos from
        # earlier tool calls, which must not make a single source ambiguous.
        if len(valid_inventory_paths) == 1:
            return next(iter(valid_inventory_paths))
        if len(valid_inventory_paths) > 1:
            raise FileNotFoundError(
                "No unambiguous active video is available. "
                "Select one of the inventoried videos: "
                f"{[Path(path).name for path in sorted(valid_inventory_paths)[:20]]}"
            )
        if len(unique_paths) == 1:
            return unique_paths[0]
        raise FileNotFoundError(
            "No unambiguous active video is available. "
            f"Known videos: {[Path(path).name for path in unique_paths[:20]]}"
        )

    ref_text = str(video_ref).strip()
    ref_name = Path(ref_text).name.lower()
    ref_stem = Path(ref_name).stem
    exact_matches: set[str] = set()
    stem_matches: set[str] = set()
    for path, aliases in aliases_by_path.items():
        if ref_name in aliases:
            exact_matches.add(path)
        elif ref_stem in {Path(alias).stem for alias in aliases}:
            stem_matches.add(path)

    relative_matches: set[str] = set()
    roots = video_reference_roots(data)
    for root in roots:
        if not root:
            continue
        if candidate := valid_path(Path(str(root)).expanduser() / ref_text):
            if not unique_paths or candidate in aliases_by_path:
                relative_matches.add(candidate)

    # A supplied relative path can disambiguate duplicate basenames. A bare
    # basename still resolves through the registered inventory first.
    if relative_matches and (Path(ref_text).parent != Path(".") or not exact_matches):
        matches = relative_matches
    else:
        matches = exact_matches or stem_matches

    if len(matches) == 1:
        return next(iter(matches))
    if len(matches) > 1:
        raise ValueError(
            f"Video reference {video_ref!r} is ambiguous. "
            f"Matches: {[Path(path).name for path in sorted(matches)]}"
        )
    # Last resort: repaired spelling (quotes, doubled extensions) and a
    # unique partial name such as an animal ID, over source videos only.
    fallback_pool = sorted(valid_inventory_paths) or unique_paths
    if fallback_pool:
        try:
            return match_video_reference(
                video_ref,
                fallback_pool,
                roots=roots,
                aliases={path: aliases_by_path.get(path, ()) for path in fallback_pool},
            )
        except FileNotFoundError:
            pass
    raise FileNotFoundError(
        f"Video reference {video_ref!r} was not found. "
        f"Known videos: {[Path(path).name for path in unique_paths[:20]]}"
    )


def data_file_kind(path: str | os.PathLike[str]) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in DOCUMENT_EXTENSIONS:
        return "document"
    if suffix in {".csv", ".tsv"}:
        return "table_data"
    if suffix in {".json", ".yaml", ".yml", ".xml"}:
        return "structured_data"
    if suffix in ARRAY_DATA_EXTENSIONS:
        return "array_data"
    if suffix in SCIENTIFIC_BINARY_SUFFIXES:
        return "scientific_binary"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    return "data_file"


def import_path(
    source_path: str | os.PathLike[str],
    *,
    experiment_manager: ExperimentManager,
    experiment_id: str,
) -> str:
    """Atomically copy a file into the owning experiment without overwriting.

    Name allocation and publication share one directory-scoped OS lock, so
    simultaneous GUI/CLI/sidecar imports cannot select the same destination.
    Readers only ever see the completed file because the copy is staged beside
    its destination and then published with :func:`os.replace`.
    """
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    target_dir = (
        experiment_manager.get_videos_path(experiment_id)
        if is_video_path(source)
        else experiment_manager.get_data_path(experiment_id)
    ).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / ".import.lock"
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            destination = target_dir / source.name
            if source == destination:
                return str(source)
            if destination.exists():
                counter = 1
                while True:
                    candidate = target_dir / f"{destination.stem}_{counter}{destination.suffix}"
                    if not candidate.exists():
                        destination = candidate
                        break
                    counter += 1

            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".import-",
                suffix=".tmp",
                dir=str(target_dir),
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            try:
                shutil.copy2(source, temporary_path)
                os.replace(temporary_path, destination)
            except BaseException:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass
                raise
            return str(destination.resolve())
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def register_video(
    analysis_data: dict[str, Any],
    video_path: str | os.PathLike[str],
    *,
    make_active: bool = True,
) -> dict[str, Any]:
    """Register a video using the canonical GUI-compatible state shape."""
    resolved = str(Path(video_path).expanduser().resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(resolved)
    metadata = analysis_data.setdefault("video_metadata", {})
    videos = metadata.setdefault("videos", {})
    video_name = Path(resolved).name
    previous = videos.get(video_name, {}) if isinstance(videos.get(video_name), dict) else {}
    previous_path = previous.get("path")
    source_changed = bool(previous_path) and (
        str(Path(str(previous_path)).expanduser().resolve()) != resolved
    )
    if source_changed:
        entry = {
            "filename": video_name,
            "path": resolved,
            "processed": False,
            "tracking_status": "pending",
        }
    else:
        entry = {
            **previous,
            "filename": video_name,
            "path": resolved,
            "processed": previous.get("processed", False),
            "tracking_status": previous.get("tracking_status", "pending"),
        }
    videos[video_name] = entry
    metadata["total_videos"] = len(videos)
    tracking = analysis_data.setdefault("tracking_state", {})
    processed_videos = tracking.setdefault("processed_videos", [])
    tracking_status = tracking.setdefault("tracking_status", {})
    tracking_results = tracking.setdefault("tracking_results", {})
    if source_changed:
        if isinstance(processed_videos, list):
            tracking["processed_videos"] = [name for name in processed_videos if name != video_name]
        if isinstance(tracking_status, dict):
            tracking_status[video_name] = "pending"
        if isinstance(tracking_results, dict):
            tracking_results.pop(video_name, None)
    elif isinstance(tracking_status, dict):
        tracking_status.setdefault(video_name, "pending")
    if make_active:
        metadata["path"] = resolved
        metadata["name"] = Path(resolved).stem
        analysis_data["active_video_path"] = resolved
        analysis_data["video_path"] = resolved
    return entry


def register_data_file(
    analysis_data: dict[str, Any],
    file_path: str | os.PathLike[str],
    *,
    make_active: bool = True,
    created_by: str = "add_data",
) -> dict[str, Any]:
    """Register a non-video file in durable analysis context."""
    resolved = str(Path(file_path).expanduser().resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(resolved)
    context = state_store.memory(analysis_data)
    files = context.setdefault("data_files", [])
    if not isinstance(files, list):
        files = []
        context["data_files"] = files
    entry = {
        "path": resolved,
        "name": Path(resolved).name,
        "suffix": Path(resolved).suffix.lower(),
        "kind": data_file_kind(resolved),
        "size_bytes": Path(resolved).stat().st_size,
        "created_by": str(created_by),
    }
    for index, existing in enumerate(files):
        if isinstance(existing, dict) and existing.get("path") == resolved:
            files[index] = {**existing, **entry}
            entry = files[index]
            break
    else:
        files.append(entry)
    if make_active:
        analysis_data["active_data_path"] = resolved
    return entry


def import_and_register(
    analysis_data: dict[str, Any],
    source_path: str | os.PathLike[str],
    *,
    experiment_manager: ExperimentManager,
    experiment_id: str,
    make_active: bool = True,
) -> tuple[str, dict[str, Any]]:
    imported = import_path(
        source_path,
        experiment_manager=experiment_manager,
        experiment_id=experiment_id,
    )
    if is_video_path(imported):
        return imported, register_video(analysis_data, imported, make_active=make_active)
    return imported, register_data_file(
        analysis_data,
        imported,
        make_active=make_active,
    )
