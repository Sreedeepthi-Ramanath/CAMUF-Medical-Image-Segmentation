from pathlib import Path
import numpy as np

# ============================================================
# Li et al. (2025) / Jungo & Reyes aligned U-E evaluation
#
# IMPORTANT:
# Threshold was selected previously on CAMUF VALIDATION data.
# It is NOT optimized on the test set.
# ============================================================

RESULT_DIR = Path("results/camuf_test_cache")

# Validation-selected threshold from:
# results/evaluation/camuf_mlp_validation_summary.json
TAU = 0.2680234113712375

files = sorted(RESULT_DIR.glob("*.npz"))

print("=" * 72)
print("CAMUF U-E — Literature-aligned evaluation")
print("=" * 72)

print(f"Test directory              : {RESULT_DIR}")
print(f"Test files                  : {len(files)}")
print(f"Frozen validation threshold : {TAU:.9f}")

if len(files) == 0:
    raise RuntimeError("No CAMUF test files found.")


# ============================================================
# Accumulators
# ============================================================

TP = 0
FP = 0
FN = 0
TN = 0

total_pixels = 0
total_error_pixels = 0
total_uncertain_pixels = 0


# ============================================================
# Test-set evaluation
# ============================================================

for idx, path in enumerate(files, start=1):

    data = np.load(path)

    uncertainty = (
        data["camuf_probability"]
        .astype(np.float32)
        .reshape(-1)
    )

    # error_target:
    # 1 = reference segmentation incorrect
    # 0 = reference segmentation correct
    error = (
        data["error_target"]
        .astype(bool)
        .reshape(-1)
    )

    # High uncertainty region U
    uncertain = uncertainty >= TAU

    TP += np.count_nonzero(uncertain & error)
    FP += np.count_nonzero(uncertain & ~error)
    FN += np.count_nonzero(~uncertain & error)
    TN += np.count_nonzero(~uncertain & ~error)

    total_pixels += error.size
    total_error_pixels += np.count_nonzero(error)
    total_uncertain_pixels += np.count_nonzero(uncertain)

    if idx % 1000 == 0 or idx == len(files):
        print(f"Processed {idx}/{len(files)}")


# ============================================================
# U-E
#
# U-E = Dice overlap between:
#
# U = thresholded high-uncertainty region
# E = actual segmentation-error region
#
# U-E = 2 |U ∩ E| / (|U| + |E|)
#
# Equivalent to:
#
# 2TP / (2TP + FP + FN)
# ============================================================

ue = (2.0 * TP) / (2.0 * TP + FP + FN)

precision = TP / (TP + FP)
recall = TP / (TP + FN)

f1 = (
    2 * precision * recall /
    (precision + recall)
)

specificity = TN / (TN + FP)

flagged_fraction = total_uncertain_pixels / total_pixels
error_prevalence = total_error_pixels / total_pixels


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 72)
print("RESULTS")
print("=" * 72)

print(f"Total pixels        : {total_pixels:,}")
print(f"Error pixels        : {total_error_pixels:,}")
print(f"Error prevalence    : {error_prevalence:.9f}")

print("\nConfusion matrix")
print("----------------")
print(f"TP : {TP:,}")
print(f"FP : {FP:,}")
print(f"FN : {FN:,}")
print(f"TN : {TN:,}")

print("\nLiterature-aligned U-E")
print("----------------------")

print(f"Frozen tau          : {TAU:.9f}")
print(f"U-E                 : {ue:.9f}")

print("\nEquivalent error-detection metrics")
print("----------------------------------")

print(f"Precision           : {precision:.9f}")
print(f"Recall              : {recall:.9f}")
print(f"F1                  : {f1:.9f}")
print(f"Specificity         : {specificity:.9f}")
print(f"Flagged fraction    : {flagged_fraction:.9f}")

print("\nSanity check")
print("------------")
print(f"|U|                 : {total_uncertain_pixels:,}")
print(f"|E|                 : {total_error_pixels:,}")
print(f"|U intersection E|  : {TP:,}")

print("\nDifference U-E vs F1:")
print(f"{abs(ue - f1):.12f}")

assert abs(ue - f1) < 1e-10

print("\nPASS: U-E equals binary error-detection F1.")
