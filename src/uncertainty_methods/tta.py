import numpy as np
import torch


def apply_tta_transform(image_tensor, transform_name):
    if transform_name == "original":
        return image_tensor.clone()

    if transform_name == "hflip":
        return torch.flip(
            image_tensor,
            dims=[3]
        )

    if transform_name == "bright":
        return image_tensor * 1.05

    if transform_name == "dark":
        return image_tensor * 0.95

    if transform_name == "noise":
        noise = torch.randn_like(
            image_tensor
        ) * 0.03

        return image_tensor + noise

    raise ValueError(
        f"Unknown TTA transform: {transform_name}"
    )


def reverse_tta_transform(
    prediction,
    transform_name
):
    if transform_name == "hflip":
        return torch.flip(
            prediction,
            dims=[3]
        )

    # Intensity transformations do not change spatial orientation.
    return prediction


def tta_prediction(
    model,
    image_tensor,
    device
):
    """
    Basic TTA using original and horizontal flip.
    """
    model.eval()

    image_tensor = image_tensor.to(
        device,
        non_blocking=True
    )

    transforms = [
        "original",
        "hflip"
    ]

    predictions = []

    with torch.no_grad():
        for transform_name in transforms:
            transformed_input = apply_tta_transform(
                image_tensor,
                transform_name
            )

            logits = model(transformed_input)
            prediction = torch.sigmoid(logits)

            prediction = reverse_tta_transform(
                prediction,
                transform_name
            )

            predictions.append(
                prediction.cpu()
            )

    all_predictions = torch.stack(
        predictions,
        dim=0
    )

    mean_prediction = all_predictions.mean(dim=0)

    uncertainty = all_predictions.var(
        dim=0,
        unbiased=False
    )

    return (
        mean_prediction.numpy(),
        uncertainty.numpy(),
        all_predictions.numpy()
    )


def enhanced_tta_prediction(
    model,
    image_tensor,
    device,
    noise_std=0.03
):
    """
    Enhanced TTA using spatial and intensity perturbations.
    """
    model.eval()

    image_tensor = image_tensor.to(
        device,
        non_blocking=True
    )

    predictions = []

    transform_names = [
        "original",
        "hflip",
        "bright",
        "dark"
    ]

    with torch.no_grad():
        for transform_name in transform_names:
            transformed_input = apply_tta_transform(
                image_tensor,
                transform_name
            )

            logits = model(transformed_input)
            prediction = torch.sigmoid(logits)

            prediction = reverse_tta_transform(
                prediction,
                transform_name
            )

            predictions.append(
                prediction.cpu()
            )

        # Use two independent noise realizations.
        for _ in range(2):
            noise = torch.randn_like(
                image_tensor
            ) * noise_std

            noisy_input = image_tensor + noise

            logits = model(noisy_input)
            prediction = torch.sigmoid(logits)

            predictions.append(
                prediction.cpu()
            )

    all_predictions = torch.stack(
        predictions,
        dim=0
    )

    mean_prediction = all_predictions.mean(dim=0)

    uncertainty = all_predictions.var(
        dim=0,
        unbiased=False
    )

    return (
        mean_prediction.numpy(),
        uncertainty.numpy(),
        all_predictions.numpy()
    )