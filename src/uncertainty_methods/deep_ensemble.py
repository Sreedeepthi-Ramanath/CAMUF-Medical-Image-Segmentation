import numpy as np
import torch

from unet import UNet


def load_ensemble_model(
    checkpoint_path,
    device,
    in_channels=4,
    out_channels=1,
    dropout=0.2
):
    model = UNet(
        in_channels=in_channels,
        out_channels=out_channels,
        dropout=dropout
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        # Supports older checkpoints containing only state_dict.
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


def ensemble_prediction(
    model_paths,
    image_tensor,
    device
):
    """
    Generate predictive mean and variance from independently
    trained segmentation models.

    image_tensor shape: (B, 4, H, W)
    """
    if len(model_paths) < 2:
        raise ValueError(
            "Deep Ensemble requires at least two "
            "independently trained models."
        )

    image_tensor = image_tensor.to(
        device,
        non_blocking=True
    )

    predictions = []

    for checkpoint_path in model_paths:
        model = load_ensemble_model(
            checkpoint_path=checkpoint_path,
            device=device,
            in_channels=4,
            out_channels=1,
            dropout=0.2
        )

        with torch.no_grad():
            logits = model(image_tensor)
            probability = torch.sigmoid(logits)

        predictions.append(
            probability.cpu()
        )

        # Release GPU memory before loading the next model.
        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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