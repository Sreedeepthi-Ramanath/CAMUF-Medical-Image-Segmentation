from pathlib import Path
import sys

print("=" * 70)
print("CAMUF 240 CLUSTER GPU CHECK")
print("=" * 70)

print("Python:", sys.version)

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("CUDA version:", torch.version.cuda)
        print("GPU count:", torch.cuda.device_count())
        print("GPU:", torch.cuda.get_device_name(0))

        props = torch.cuda.get_device_properties(0)
        print(
            "GPU memory:",
            round(props.total_memory / 1024**3, 2),
            "GiB",
        )

        # Tiny real CUDA calculation
        x = torch.randn(1024, 1024, device="cuda")
        y = x @ x
        print("CUDA tensor test:", float(y.mean()))

except Exception as exc:
    print("TORCH/CUDA ERROR:", repr(exc))
    raise

root = Path("/a/mm")

paths = {
    "project": root,
    "images": root / "data" / "images",
    "masks": root / "data" / "masks",
    "checkpoint": root / "checkpoints" / "unet_240_best.pth",
    "test split": root / "splits" / "test_patients.npy",
    "MC script": root / "04_generate_uncertainty_240.py",
}

print()
print("RESOURCE CHECK")
print("-" * 70)

for name, path in paths.items():
    print(f"{name:12s}: {path.exists()}  {path}")

image_count = len(list((root / "data" / "images").glob("*.npy")))
mask_count = len(list((root / "data" / "masks").glob("*.npy")))

print()
print("Images:", image_count)
print("Masks :", mask_count)

assert image_count == 16434
assert mask_count == 16434

print()
print("✓ GPU and shared-data checks completed successfully.")
print("=" * 70)
