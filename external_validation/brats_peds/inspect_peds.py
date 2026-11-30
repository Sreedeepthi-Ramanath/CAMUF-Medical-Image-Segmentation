import os
import nibabel as nib
import numpy as np

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    os.path.expanduser("~/Uncertainity_aware_Medical_imaage_segmentation")
)

DATA = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/BraTS-PEDs-External30"
)

patients = sorted([
    p for p in os.listdir(DATA)
    if os.path.isdir(os.path.join(DATA, p))
])

patient = patients[0]
pdir = os.path.join(DATA, patient)

print("=" * 70)
print("Patient:", patient)
print("=" * 70)

suffixes = {
    "T1n": "t1n",
    "T1c": "t1c",
    "T2w": "t2w",
    "T2f": "t2f",
    "SEG": "seg",
}

for name, suffix in suffixes.items():

    path = os.path.join(
        pdir,
        f"{patient}-{suffix}.nii.gz"
    )

    img = nib.load(path)
    data = img.get_fdata()

    print(f"\n{name}")
    print("  shape:       ", data.shape)
    print("  voxel size:  ", img.header.get_zooms()[:3])
    print("  dtype:       ", img.get_data_dtype())
    print("  min/max:     ", float(data.min()), float(data.max()))

    if name == "SEG":
        values, counts = np.unique(data, return_counts=True)

        print("  labels:      ", values)
        print("  label counts:")

        for value, count in zip(values, counts):
            print(f"      {value}: {count}")

        tumor_slices = np.where(
            np.any(data > 0, axis=(0, 1))
        )[0]

        print("  tumor slices:", len(tumor_slices))

        if len(tumor_slices):
            print(
                "  tumor range: ",
                int(tumor_slices.min()),
                "-",
                int(tumor_slices.max())
            )

print("\nAffine:")
print(nib.load(
    os.path.join(pdir, f"{patient}-t2f.nii.gz")
).affine)
