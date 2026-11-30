import numpy as np

def uncertainty_quality(mean_pred, uncertainty, mask):
    binary_pred = (mean_pred > 0.5).astype(np.float32)
    mask_np = mask.squeeze().astype(np.float32)

    error_map = binary_pred != mask_np

    tumor_unc = uncertainty[mask_np == 1].mean()
    bg_unc = uncertainty[mask_np == 0].mean()
    tumor_bg_ratio = tumor_unc / (bg_unc + 1e-8)

    if error_map.sum() > 0:
        error_unc = uncertainty[error_map].mean()
    else:
        error_unc = 0

    correct_unc = uncertainty[~error_map].mean()
    error_correct_ratio = error_unc / (correct_unc + 1e-8)

    return tumor_bg_ratio, error_correct_ratio