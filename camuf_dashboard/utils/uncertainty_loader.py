from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import streamlit as st


CACHE_PATTERN = re.compile(
    r"^(BraTS-GLI-\d{5}-\d{3})_slice_(\d+)\.npz$"
)


def parse_cache_filename(
    filename: str,
) -> tuple[str, int]:
    match = CACHE_PATTERN.match(filename)

    if match is None:
        raise ValueError(
            f"Unexpected cache filename: {filename}"
        )

    return match.group(1), int(match.group(2))


@st.cache_data(show_spinner=False)
def discover_common_cache_files(
    cache_directories: Dict[str, Path],
) -> Dict[str, List[str]]:
    """
    Find cache filenames available for every uncertainty method
    and group them by patient.
    """

    filename_sets = []

    for directory in cache_directories.values():
        if not directory.exists():
            return {}

        filename_sets.append(
            {
                path.name
                for path in directory.glob("*.npz")
            }
        )

    if not filename_sets:
        return {}

    common_names = set.intersection(
        *filename_sets
    )

    patient_files: Dict[str, List[str]] = {}

    for filename in common_names:
        try:
            patient_id, _ = parse_cache_filename(
                filename
            )
        except ValueError:
            continue

        patient_files.setdefault(
            patient_id,
            [],
        ).append(filename)

    for patient_id in patient_files:
        patient_files[patient_id].sort(
            key=lambda name: parse_cache_filename(
                name
            )[1]
        )

    return dict(
        sorted(patient_files.items())
    )


@st.cache_data(show_spinner=False)
def load_npz_dictionary(
    path: Path,
) -> Dict[str, np.ndarray]:
    with np.load(
        path,
        allow_pickle=True,
    ) as data:
        return {
            key: np.asarray(data[key])
            for key in data.files
        }


@st.cache_resource(show_spinner=False)
def load_joblib_object(
    path: Path,
) -> Any:
    return joblib.load(path)


def extract_calibrator(
    loaded_object: Any,
) -> Any:
    """
    Saved calibrator files in this project contain dictionaries.
    This also supports a directly saved sklearn calibrator.
    """

    if isinstance(loaded_object, dict):
        if "calibrator" not in loaded_object:
            raise KeyError(
                "Saved calibrator dictionary has no "
                "'calibrator' entry."
            )

        return loaded_object["calibrator"]

    return loaded_object


def apply_calibrator(
    loaded_object: Any,
    uncertainty: np.ndarray,
) -> np.ndarray:
    calibrator = extract_calibrator(
        loaded_object
    )

    original_shape = uncertainty.shape

    flat_uncertainty = (
        uncertainty
        .astype(np.float64)
        .reshape(-1)
    )

    calibrated = calibrator.predict(
        flat_uncertainty
    )

    calibrated = np.clip(
        calibrated,
        0.0,
        1.0,
    )

    return calibrated.reshape(
        original_shape
    ).astype(np.float32)


def robust_display_limit(
    values: np.ndarray,
    percentile: float = 99.5,
) -> float:
    positive_values = values[
        np.isfinite(values)
        & (values > 0)
    ]

    if positive_values.size == 0:
        return 1.0

    limit = float(
        np.percentile(
            positive_values,
            percentile,
        )
    )

    if limit <= 0:
        return 1.0

    return limit
