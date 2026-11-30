from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import streamlit as st


PATIENT_PATTERN = re.compile(
    r"^(BraTS-GLI-\d{5}-\d{3})_slice_(\d+)$"
)


def parse_slice_filename(filename: str) -> tuple[str, int]:
    stem = Path(filename).stem
    match = PATIENT_PATTERN.match(stem)

    if match is None:
        raise ValueError(
            f"Unexpected slice filename: {filename}"
        )

    patient_id = match.group(1)
    slice_index = int(match.group(2))

    return patient_id, slice_index


@st.cache_data(show_spinner=False)
def discover_patient_slices(
    image_directory: Path,
) -> Dict[str, List[Path]]:
    patient_files: Dict[str, List[Path]] = {}

    for path in image_directory.glob("*.npy"):
        try:
            patient_id, slice_index = (
                parse_slice_filename(path.name)
            )
        except ValueError:
            continue

        patient_files.setdefault(
            patient_id,
            [],
        ).append(path)

    for patient_id in patient_files:
        patient_files[patient_id].sort(
            key=lambda item: parse_slice_filename(
                item.name
            )[1]
        )

    return dict(
        sorted(patient_files.items())
    )


@st.cache_data(show_spinner=False)
def load_multimodal_slice(
    path: Path,
) -> np.ndarray:
    image = np.load(path).astype(np.float32)

    if image.ndim != 3:
        raise ValueError(
            f"Expected [channels, height, width], got "
            f"{image.shape} for {path}"
        )

    if image.shape[0] != 4:
        raise ValueError(
            f"Expected four MRI modalities, got "
            f"{image.shape[0]} for {path}"
        )

    return image


@st.cache_data(show_spinner=False)
def load_mask(
    path: Path,
) -> np.ndarray:
    mask = np.load(path)

    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]

    if mask.ndim != 2:
        raise ValueError(
            f"Expected 2-D mask, got {mask.shape}"
        )

    return mask.astype(np.uint8)


def normalize_for_display(
    image: np.ndarray,
) -> np.ndarray:
    image = image.astype(np.float32)

    finite_mask = np.isfinite(image)

    if not np.any(finite_mask):
        return np.zeros_like(
            image,
            dtype=np.float32,
        )

    values = image[finite_mask]

    lower = np.percentile(values, 1)
    upper = np.percentile(values, 99)

    if upper <= lower:
        return np.zeros_like(
            image,
            dtype=np.float32,
        )

    normalized = (
        image - lower
    ) / (
        upper - lower
    )

    return np.clip(
        normalized,
        0.0,
        1.0,
    )
