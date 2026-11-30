from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"

IMAGE_DIR = (
    DATA_DIR
    / "processed_multimodal"
    / "images"
)

MASK_DIR = (
    DATA_DIR
    / "processed_multimodal"
    / "masks"
)

CAMUF_TEST_CACHE_DIR = (
    RESULTS_DIR
    / "camuf_test_cache"
)

UNCERTAINTY_CACHE_DIR = (
    RESULTS_DIR
    / "uncertainty_cache"
)

MC_DROPOUT_CACHE_DIR = (
    UNCERTAINTY_CACHE_DIR
    / "mc_dropout"
)

TTA_CACHE_DIR = (
    UNCERTAINTY_CACHE_DIR
    / "tta"
)

DEEP_ENSEMBLE_CACHE_DIR = (
    UNCERTAINTY_CACHE_DIR
    / "deep_ensemble"
)

FINAL_RESULTS_DIR = (
    RESULTS_DIR
    / "final_results"
)

EVALUATION_DIR = (
    RESULTS_DIR
    / "evaluation"
)

FIGURE_DIR = (
    RESULTS_DIR
    / "figures"
    / "final_report"
)

CALIBRATOR_DIR = (
    RESULTS_DIR
    / "calibrators"
)

CAMUF_MODEL_DIR = (
    RESULTS_DIR
    / "camuf"
    / "models"
)
