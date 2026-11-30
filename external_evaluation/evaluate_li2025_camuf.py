from pathlib import Path
import numpy as np

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

RESULT_DIR = Path("results/camuf_test_cache")

# Change this ONLY if your CAMUF .npz files are elsewhere.
NPZ_FILES = sorted(RESULT_DIR.rglob("*.npz"))

N_BINS = 1000

print("=" * 70)
print("Li et al. (2025) literature-aligned CAMUF evaluation")
print("=" * 70)
print(f"Result directory : {RESULT_DIR}")
print(f"NPZ files found  : {len(NPZ_FILES)}")

if len(NPZ_FILES) == 0:
    raise RuntimeError(
        f"No .npz files found under {RESULT_DIR}. "
        "Please point RESULT_DIR to the folder containing CAMUF test predictions."
    )


# ------------------------------------------------------------
# ACCUMULATORS
# ------------------------------------------------------------

correct_hist = np.zeros(N_BINS, dtype=np.float64)
incorrect_hist = np.zeros(N_BINS, dtype=np.float64)

n_correct = 0
n_incorrect = 0

camuf_min = np.inf
camuf_max = -np.inf


# ------------------------------------------------------------
# FIRST PASS
# Determine CAMUF range and inspect files
# ------------------------------------------------------------

print("\nChecking files...")

for i, file_path in enumerate(NPZ_FILES):

    data = np.load(file_path)

    required = {
        "camuf_probability",
        "error_target",
        "reference_probability",
        "reference_prediction",
        "ground_truth",
    }

    missing = required - set(data.files)

    if missing:
        raise KeyError(
            f"{file_path} is missing keys: {missing}\n"
            f"Available keys: {data.files}"
        )

    u = data["camuf_probability"].astype(np.float32)

    camuf_min = min(camuf_min, float(u.min()))
    camuf_max = max(camuf_max, float(u.max()))

    if i == 0:
        print("\nExample file:")
        print(file_path)
        print("Keys:", data.files)
        print("CAMUF shape:", u.shape)
        print("Error target shape:", data["error_target"].shape)


print(f"\nCAMUF range: [{camuf_min:.8f}, {camuf_max:.8f}]")


# ------------------------------------------------------------
# Histogram range
# CAMUF is a probability, so [0,1] is the natural range.
# ------------------------------------------------------------

bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)


# ------------------------------------------------------------
# SECOND PASS
# Build uncertainty distributions for correct / incorrect pixels
# ------------------------------------------------------------

print("\nBuilding uncertainty distributions...")

for idx, file_path in enumerate(NPZ_FILES, start=1):

    data = np.load(file_path)

    uncertainty = data["camuf_probability"].astype(np.float32).reshape(-1)

    # CAMUF's target:
    # 1 = DE reference segmentation is incorrect
    # 0 = DE reference segmentation is correct
    error = data["error_target"].astype(bool).reshape(-1)

    incorrect_u = uncertainty[error]
    correct_u = uncertainty[~error]

    n_incorrect += incorrect_u.size
    n_correct += correct_u.size

    h_i, _ = np.histogram(
        incorrect_u,
        bins=bin_edges
    )

    h_c, _ = np.histogram(
        correct_u,
        bins=bin_edges
    )

    incorrect_hist += h_i
    correct_hist += h_c

    if idx % 1000 == 0 or idx == len(NPZ_FILES):
        print(f"Processed {idx}/{len(NPZ_FILES)} files")


# ------------------------------------------------------------
# Convert to probability distributions
#
# Li et al. compare uncertainty distributions of correct and
# incorrect pixels. We normalize each distribution separately.
# ------------------------------------------------------------

incorrect_dist = incorrect_hist / max(incorrect_hist.sum(), 1)
correct_dist = correct_hist / max(correct_hist.sum(), 1)


# ------------------------------------------------------------
# UCM
#
# Eq. 12 from Li et al.:
#
# integral min(mu_i(u), mu_c(u))
# --------------------------------
# integral mu_i(u) + integral mu_c(u)
#
# Since both distributions are normalized to integrate to 1,
# denominator = 2.
# ------------------------------------------------------------

overlap = np.minimum(incorrect_dist, correct_dist).sum()

ucm = overlap / 2.0


# ------------------------------------------------------------
# Find optimal threshold according to Li et al. Eq. 13
#
# For every candidate threshold tau:
#
# confused errors   = incorrect pixels with uncertainty <= tau
# confused corrects = correct pixels with uncertainty > tau
#
# UCM(tau) = (incorrect_low + correct_high) / 2
#
# Choose tau that MINIMIZES UCM(tau).
# ------------------------------------------------------------

bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

# cumulative probability of incorrect pixels below threshold
incorrect_cdf = np.cumsum(incorrect_dist)

# probability of correct pixels above threshold
correct_upper = 1.0 - np.cumsum(correct_dist)

ucm_curve = (incorrect_cdf + correct_upper) / 2.0

best_idx = int(np.argmin(ucm_curve))

tau = float(bin_centers[best_idx])
ucm_tau = float(ucm_curve[best_idx])

incorrect_low = float(incorrect_cdf[best_idx])
correct_high = float(correct_upper[best_idx])
# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------


print(f"UCM distribution overlap : {ucm:.6f}")
print(f"Optimal tau              : {tau:.6f}")
print(f"UCM(tau)                 : {ucm_tau:.6f}")
print(f"Incorrect below tau      : {incorrect_low:.6f}")
print(f"Correct above tau        : {correct_high:.6f}")