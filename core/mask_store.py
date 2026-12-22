"""Compressed mask storage helpers.

Mask arrays are often the largest local artifacts BehaveAgent writes.  This
module keeps the storage format small and lazy-readable without pushing mask
payloads into agent state.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from core.file_store import atomic_output_path

H5_MASK_EXTENSIONS = {".h5d", ".h5", ".hdf5"}
RIGID_MASK_TRACK_FORMAT = "behaveagent_rigid_mask_track"


def is_h5_mask_path(path: str | os.PathLike[str] | None) -> bool:
    if not path:
        return False
    return Path(path).suffix.lower() in H5_MASK_EXTENSIONS


def with_h5d_suffix(path: str | os.PathLike[str]) -> str:
    candidate = Path(path)
    if candidate.suffix.lower() in H5_MASK_EXTENSIONS:
        return str(candidate)
    return str(candidate.with_suffix(".h5d"))


def _chunks_for(shape: tuple[int, ...]) -> tuple[int, ...] | None:
    if not shape:
        return None
    if len(shape) == 4:
        return (1, 1, min(int(shape[2]), 256), min(int(shape[3]), 256))
    if len(shape) == 3:
        return (1, min(int(shape[1]), 256), min(int(shape[2]), 256))
    if len(shape) == 2 and max(shape) > 4096:
        return (1, min(int(shape[1]), 4096))
    return None


def _create_dataset(handle: h5py.File, name: str, array: Any, *, compress: bool) -> None:
    data = np.asarray(array)
    kwargs: dict[str, Any] = {}
    if compress and data.size > 0:
        kwargs.update(
            {
                "compression": "gzip",
                "compression_opts": 4,
                "shuffle": True,
            }
        )
        chunks = _chunks_for(tuple(data.shape))
        if chunks:
            kwargs["chunks"] = chunks
    handle.create_dataset(name, data=data, **kwargs)


class _MaskFile:
    """Keep the file open for lazy reads only if its datasets pass validation."""

    @contextmanager
    def _open_for_validation(self, path):
        self.path = str(path)
        self._handle = h5py.File(self.path, "r")
        try:
            yield self._handle
        except BaseException:
            self.close()
            raise

    def _require_dataset(self, name: str) -> h5py.Dataset:
        value = self._handle[name]
        if not isinstance(value, h5py.Dataset):
            raise ValueError(f"Expected an HDF5 dataset named {name!r} in {self.path}.")
        return value

    def close(self) -> None:
        try:
            self._handle.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class H5Array(_MaskFile):
    """Array-like read access to one dataset in an HDF5 file."""

    def __init__(self, path: str | os.PathLike[str], dataset: str = "masks"):
        with self._open_for_validation(path) as handle:
            if dataset not in handle:
                # Older mask files can use a custom name for their only dataset.
                dataset = next((key for key, item in handle.items() if isinstance(item, h5py.Dataset)), None)
                if dataset is None:
                    raise KeyError(f"No datasets found in {self.path}")
            self.dataset_name = dataset
            self._dataset = self._require_dataset(dataset)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._dataset.shape)

    @property
    def ndim(self) -> int:
        return len(self._dataset.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._dataset.dtype

    def __getitem__(self, item):
        return self._dataset[item]

    def __array__(self, dtype=None):
        arr = np.asarray(self._dataset)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr


class RigidMaskTrackArray(_MaskFile):
    """Lazy framewise mask view backed by one mask and rigid translations.

    This preserves the ordinary ``(frames, objects, height, width)`` mask
    interface without storing the same object/background raster once per
    frame.  It is intended for a reviewed rigid region whose shape is fixed
    while its position changes over time.
    """

    def __init__(self, path: str | os.PathLike[str]):
        with self._open_for_validation(path) as handle:
            missing = sorted({"reference_mask", "translations_px"} - set(handle))
            if missing:
                raise KeyError(f"Rigid mask track {self.path} is missing dataset(s): {missing}")
            self._reference = self._require_dataset("reference_mask")
            self._translations = self._require_dataset("translations_px")
            if self._reference.ndim != 2:
                raise ValueError(f"Rigid mask reference must be 2D, got {self._reference.shape}.")
            if self._translations.ndim != 2 or self._translations.shape[1] != 2:
                raise ValueError(
                    f"Rigid mask translations must have shape (frames, 2), got {self._translations.shape}."
                )

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (
            int(self._translations.shape[0]),
            1,
            int(self._reference.shape[0]),
            int(self._reference.shape[1]),
        )

    @property
    def ndim(self) -> int:
        return 4

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.uint8)

    @staticmethod
    def _translated_mask(reference: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """Translate a binary raster without wraparound or interpolation."""
        height, width = reference.shape
        shift_x = int(np.rint(float(dx)))
        shift_y = int(np.rint(float(dy)))
        output = np.zeros((height, width), dtype=np.uint8)

        source_x0 = max(0, -shift_x)
        source_y0 = max(0, -shift_y)
        dest_x0 = max(0, shift_x)
        dest_y0 = max(0, shift_y)
        copy_width = min(width - source_x0, width - dest_x0)
        copy_height = min(height - source_y0, height - dest_y0)
        if copy_width <= 0 or copy_height <= 0:
            return output
        output[
            dest_y0 : dest_y0 + copy_height,
            dest_x0 : dest_x0 + copy_width,
        ] = reference[
            source_y0 : source_y0 + copy_height,
            source_x0 : source_x0 + copy_width,
        ]
        return output

    def _frame(self, frame_index: int) -> np.ndarray:
        frame = int(frame_index)
        if frame < 0:
            frame += self.shape[0]
        if frame < 0 or frame >= self.shape[0]:
            raise IndexError(f"Rigid mask frame index out of range: {frame_index}")
        dx, dy = np.asarray(self._translations[frame], dtype=np.float64)
        reference = (np.asarray(self._reference) > 0).astype(np.uint8)
        return self._translated_mask(reference, dx, dy)

    def __getitem__(self, item):
        # The canonical consumers request masks[frame, object].  Supporting
        # that path directly keeps access lazy and prevents accidental loading
        # of an entire long video into RAM.
        selectors = item if isinstance(item, tuple) else (item,)
        if len(selectors) >= 2 and isinstance(selectors[0], (int, np.integer)):
            object_selector = selectors[1]
            if not isinstance(object_selector, (int, np.integer)):
                raise TypeError("Rigid mask tracks contain one object; select object index 0.")
            object_index = int(object_selector)
            if object_index not in {0, -1}:
                raise IndexError(f"Rigid mask object index out of range: {object_index}")
            mask = self._frame(int(selectors[0]))
            if len(selectors) > 2:
                mask = mask[selectors[2:]]
            return mask
        if len(selectors) == 1 and isinstance(selectors[0], (int, np.integer)):
            return self._frame(int(selectors[0]))[None, ...]
        raise TypeError(
            "Rigid mask tracks are lazy. Select one frame and object, for example "
            "masks[frame_index, 0], or use load_segmentation_mask_frame()."
        )

    def __array__(self, dtype=None):
        raise TypeError(
            "Refusing to materialize a full rigid mask track. Use framewise access "
            "or its compact centroids/translations arrays."
        )


def save_mask_h5d(
    path: str | os.PathLike[str],
    *,
    masks: np.ndarray,
    areas: np.ndarray | None = None,
    centroids: np.ndarray | None = None,
    bboxes: np.ndarray | None = None,
    attrs: dict[str, Any] | None = None,
) -> str:
    out_path = with_h5d_suffix(path)
    with atomic_output_path(out_path) as staged, h5py.File(staged, "w") as handle:
        handle.attrs["format"] = "behaveagent_mask_store"
        handle.attrs["version"] = 1
        if attrs:
            for key, value in attrs.items():
                if value is not None:
                    handle.attrs[str(key)] = value
        _create_dataset(handle, "masks", np.asarray(masks, dtype=np.uint8), compress=True)
        if areas is not None:
            _create_dataset(handle, "areas", areas, compress=False)
        if centroids is not None:
            _create_dataset(handle, "centroids", centroids, compress=False)
        if bboxes is not None:
            _create_dataset(handle, "bboxes", bboxes, compress=False)
    return out_path


def save_rigid_mask_track_h5d(
    path: str | os.PathLike[str],
    *,
    reference_mask: np.ndarray,
    translations_px: np.ndarray,
    areas: np.ndarray | None = None,
    centroids: np.ndarray | None = None,
    bboxes: np.ndarray | None = None,
    attrs: dict[str, Any] | None = None,
) -> str:
    """Save a compact rigid temporal mask track.

    ``translations_px`` uses ``(dx, dy)`` relative to ``reference_mask`` and
    has one row per video frame.  Scientific calculations can use the float
    translations/centroids directly; raster consumers receive a nearest-pixel
    translated binary mask lazily through :func:`open_mask_array`.
    """
    reference = (np.asarray(reference_mask) > 0).astype(np.uint8)
    translations = np.asarray(translations_px, dtype=np.float32)
    if reference.ndim != 2:
        raise ValueError(f"reference_mask must be 2D, got {reference.shape}.")
    if translations.ndim != 2 or translations.shape[1] != 2:
        raise ValueError(f"translations_px must have shape (frames, 2), got {translations.shape}.")

    out_path = with_h5d_suffix(path)
    with atomic_output_path(out_path) as staged, h5py.File(staged, "w") as handle:
        handle.attrs["format"] = RIGID_MASK_TRACK_FORMAT
        handle.attrs["version"] = 1
        handle.attrs["frame_count"] = int(translations.shape[0])
        handle.attrs["object_count"] = 1
        handle.attrs["height"] = int(reference.shape[0])
        handle.attrs["width"] = int(reference.shape[1])
        if attrs:
            for key, value in attrs.items():
                if value is not None:
                    handle.attrs[str(key)] = value
        _create_dataset(handle, "reference_mask", reference, compress=True)
        _create_dataset(handle, "translations_px", translations, compress=True)
        if areas is not None:
            _create_dataset(handle, "areas", areas, compress=False)
        if centroids is not None:
            _create_dataset(handle, "centroids", centroids, compress=False)
        if bboxes is not None:
            _create_dataset(handle, "bboxes", bboxes, compress=False)
    return out_path


def open_mask_array(path: str | os.PathLike[str], dataset: str = "masks", mmap_mode: str | None = None):
    path_str = str(path)
    suffix = Path(path_str).suffix.lower()
    if suffix in H5_MASK_EXTENSIONS:
        with h5py.File(path_str, "r") as handle:
            store_format = str(handle.attrs.get("format") or "")
        if store_format == RIGID_MASK_TRACK_FORMAT and dataset == "masks":
            return RigidMaskTrackArray(path_str)
        return H5Array(path_str, dataset=dataset)
    raise ValueError(f"Unsupported mask array format: {path_str}")


def save_sparse_mask_sidecar(
    path: str | os.PathLike[str],
    *,
    frame_indices: np.ndarray,
    masks: np.ndarray,
    valid: np.ndarray,
    total_frames: int | np.ndarray,
    height: int | np.ndarray,
    width: int | np.ndarray,
) -> str:
    out_path = with_h5d_suffix(path)
    total_frames_arr = np.asarray(total_frames, dtype=np.int64).reshape(-1)
    height_arr = np.asarray(height, dtype=np.int64).reshape(-1)
    width_arr = np.asarray(width, dtype=np.int64).reshape(-1)
    with atomic_output_path(out_path) as staged, h5py.File(staged, "w") as handle:
        handle.attrs["format"] = "behaveagent_sparse_mask_sidecar"
        handle.attrs["version"] = 1
        _create_dataset(handle, "frame_indices", np.asarray(frame_indices, dtype=np.int64), compress=False)
        _create_dataset(handle, "masks", np.asarray(masks, dtype=np.uint8), compress=True)
        _create_dataset(handle, "valid", np.asarray(valid, dtype=np.uint8), compress=False)
        _create_dataset(handle, "total_frames", total_frames_arr, compress=False)
        _create_dataset(handle, "height", height_arr, compress=False)
        _create_dataset(handle, "width", width_arr, compress=False)
    return out_path


def load_sparse_mask_sidecar(
    path: str | os.PathLike[str], *, object_slice: slice | None = None
) -> dict[str, np.ndarray]:
    path_str = str(path)
    suffix = Path(path_str).suffix.lower()
    if suffix in H5_MASK_EXTENSIONS:
        with h5py.File(path_str, "r") as data:
            masks_ds = data["masks"]
            masks = np.asarray(masks_ds[:, object_slice] if object_slice is not None else masks_ds)
            valid = np.asarray(
                data["valid"][:, object_slice]
                if object_slice is not None and "valid" in data
                else data["valid"]
            )
            return {
                "frame_indices": np.asarray(data["frame_indices"], dtype=np.int64),
                "masks": masks,
                "valid": valid,
                "total_frames": np.asarray(data["total_frames"])
                if "total_frames" in data
                else np.asarray([0], dtype=np.int64),
                "height": np.asarray(data["height"])
                if "height" in data
                else np.asarray([masks.shape[2]], dtype=np.int64),
                "width": np.asarray(data["width"])
                if "width" in data
                else np.asarray([masks.shape[3]], dtype=np.int64),
            }
    raise ValueError(f"Unsupported sparse mask sidecar format: {path_str}")


def describe_array_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    path_str = str(path)
    suffix = Path(path_str).suffix.lower()
    if suffix == ".npy":
        arr = np.load(path_str, mmap_mode="r")
        return {"format": "npy", "shape": list(arr.shape), "dtype": str(arr.dtype)}
    if suffix == ".npz":
        with np.load(path_str) as data:
            return {
                "format": "npz",
                "files": {
                    key: {"shape": list(data[key].shape), "dtype": str(data[key].dtype)} for key in data.files
                },
            }
    if suffix in H5_MASK_EXTENSIONS:
        with h5py.File(path_str, "r") as handle:
            store_format = str(handle.attrs.get("format") or "")
            if store_format == RIGID_MASK_TRACK_FORMAT:
                return {
                    "format": store_format,
                    "shape": [
                        int(handle.attrs["frame_count"]),
                        int(handle.attrs.get("object_count", 1)),
                        int(handle.attrs["height"]),
                        int(handle.attrs["width"]),
                    ],
                    "dtype": "uint8",
                    "datasets": {
                        key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                        for key, value in handle.items()
                        if isinstance(value, h5py.Dataset)
                    },
                }
            return {
                "format": suffix.lstrip("."),
                "datasets": {
                    key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                    for key, value in handle.items()
                    if isinstance(value, h5py.Dataset)
                },
            }
    raise ValueError(f"Unsupported array file format: {path_str}")
