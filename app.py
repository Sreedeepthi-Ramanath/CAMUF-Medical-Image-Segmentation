import os
import sys
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt

sys.path.append("src")

from unet import UNet
from uncertainty import mc_dropout_prediction


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH_MC = "results/models/unet_mc_dropout_full.pth"
ENSEMBLE_PATHS = [
    "results/models/unet_ensemble_seed1.pth",
    "results/models/unet_ensemble_seed2.pth",
    "results/models/unet_ensemble_seed3.pth",
]

IMAGE_DIR = "data/processed/images"
MASK_DIR = "data/processed/masks"


st.set_page_config(
    page_title="Uncertainty-Aware Brain Tumor Segmentation",
    layout="wide"
)

st.title("🧠 Uncertainty-Aware Brain Tumor Segmentation")
st.write("Compare MC Dropout, Test-Time Augmentation, and Deep Ensemble uncertainty maps.")


@st.cache_resource
def load_model(path):
    model = UNet(in_channels=1, out_channels=1, dropout=0.2).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


@st.cache_resource
def load_ensemble(paths):
    models = []
    for path in paths:
        model = UNet(in_channels=1, out_channels=1, dropout=0.2).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()
        models.append(model)
    return models


model_mc = load_model(MODEL_PATH_MC)
ensemble_models = load_ensemble(ENSEMBLE_PATHS)


def tta_prediction(model, image_tensor):
    model.eval()
    preds = []

    transforms = ["original", "hflip", "vflip", "hvflip"]

    with torch.no_grad():
        for t in transforms:
            x = image_tensor.clone()

            if t == "hflip":
                x = torch.flip(x, dims=[3])
            elif t == "vflip":
                x = torch.flip(x, dims=[2])
            elif t == "hvflip":
                x = torch.flip(x, dims=[2, 3])

            pred = torch.sigmoid(model(x))

            if t == "hflip":
                pred = torch.flip(pred, dims=[3])
            elif t == "vflip":
                pred = torch.flip(pred, dims=[2])
            elif t == "hvflip":
                pred = torch.flip(pred, dims=[2, 3])

            preds.append(pred.cpu().numpy())

    preds = np.array(preds)
    mean_pred = preds.mean(axis=0).squeeze()
    uncertainty = preds.var(axis=0).squeeze()

    return mean_pred, uncertainty


def ensemble_prediction(models, image_tensor):
    preds = []

    with torch.no_grad():
        for model in models:
            model.eval()
            pred = torch.sigmoid(model(image_tensor)).cpu().numpy()
            preds.append(pred)

    preds = np.array(preds)
    mean_pred = preds.mean(axis=0).squeeze()
    uncertainty = preds.var(axis=0).squeeze()

    return mean_pred, uncertainty


def create_overlay(image, prediction, uncertainty):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, cmap="gray")
    ax.imshow(uncertainty, cmap="jet", alpha=0.45)
    ax.contour(prediction, colors="white", linewidths=0.8)
    ax.axis("off")
    return fig


def show_image(title, image, cmap="gray"):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")
    st.pyplot(fig)


image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.endswith(".npy")])
mask_files = sorted([f for f in os.listdir(MASK_DIR) if f.endswith(".npy")])


with st.sidebar:
    st.header("1. Select MRI Slice")

    selected_file = st.selectbox(
        "Choose validation slice",
        image_files
    )

    method = st.radio(
        "2. Choose uncertainty method",
        ["MC Dropout", "TTA", "Deep Ensemble"]
    )

    threshold = st.slider("Prediction threshold", 0.1, 0.9, 0.5, 0.05)

    run_button = st.button("Run Inference")


if run_button:
    image_path = os.path.join(IMAGE_DIR, selected_file)
    mask_path = os.path.join(MASK_DIR, selected_file)

    image = np.load(image_path).astype(np.float32)
    mask = np.load(mask_path).astype(np.float32)

    image_tensor = torch.tensor(image).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    if method == "MC Dropout":
        mean_pred, uncertainty = mc_dropout_prediction(
            model=model_mc,
            image_tensor=image_tensor,
            device=DEVICE,
            num_samples=30
        )

    elif method == "TTA":
        mean_pred, uncertainty = tta_prediction(
            model=model_mc,
            image_tensor=image_tensor
        )

    else:
        mean_pred, uncertainty = ensemble_prediction(
            models=ensemble_models,
            image_tensor=image_tensor
        )

    binary_pred = (mean_pred > threshold).astype(np.float32)

    mean_unc = uncertainty.mean()
    max_unc = uncertainty.max()

    tumor_unc = uncertainty[mask == 1].mean() if np.sum(mask == 1) > 0 else 0
    bg_unc = uncertainty[mask == 0].mean() if np.sum(mask == 0) > 0 else 0
    ratio = tumor_unc / (bg_unc + 1e-8)

    st.success(f"Inference complete using {method}")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_image("Input MRI", image, cmap="gray")

    with col2:
        show_image("Ground Truth", mask, cmap="gray")

    with col3:
        show_image("Predicted Mask", binary_pred, cmap="gray")

    with col4:
        show_image("Uncertainty Heatmap", uncertainty, cmap="jet")

    st.subheader("Overlay")

    overlay_fig = create_overlay(image, binary_pred, uncertainty)
    st.pyplot(overlay_fig)

    st.subheader("Uncertainty Metrics")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Mean Uncertainty", f"{mean_unc:.6f}")
    m2.metric("Max Uncertainty", f"{max_unc:.6f}")
    m3.metric("Tumor Uncertainty", f"{tumor_unc:.6f}")
    m4.metric("Tumor/Background Ratio", f"{ratio:.2f}×")

    st.subheader("Confidence Warning")

    if ratio > 100:
        st.warning("High uncertainty detected in tumor region. Expert review recommended.")
    else:
        st.info("Uncertainty level is relatively low.")

else:
    st.info("Select an MRI slice and method, then click Run Inference.")