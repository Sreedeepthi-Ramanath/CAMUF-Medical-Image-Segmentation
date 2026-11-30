import numpy as np
import torch
import torch.nn as nn


def enable_dropout(model):
    """
    Enable dropout layers during inference while leaving
    BatchNorm and other layers in evaluation mode.
    """
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def mc_dropout_prediction(
    model,
    image_tensor,
    device,
    num_samples=30
):
    """
    Perform Monte Carlo Dropout inference.

    Parameters
    ----------
    model:
        Trained segmentation model.
    image_tensor:
        Tensor with shape (B, 4, H, W).
    device:
        CUDA or CPU device.
    num_samples:
        Number of stochastic forward passes.

    Returns
    -------
    mean_prediction:
        Mean segmentation probability, shape (B, 1, H, W).
    uncertainty:
        Predictive variance, shape (B, 1, H, W).
    all_predictions:
        Individual stochastic predictions,
        shape (T, B, 1, H, W).
    """
    model.eval()
    enable_dropout(model)

    image_tensor = image_tensor.to(
        device,
        non_blocking=True
    )

    predictions = []

    with torch.no_grad():
        for _ in range(num_samples):
            logits = model(image_tensor)
            probabilities = torch.sigmoid(logits)

            predictions.append(
                probabilities.cpu()
            )

    all_predictions = torch.stack(
        predictions,
        dim=0
    )

    mean_prediction = all_predictions.mean(dim=0)

    # unbiased=False is appropriate for predictive variance here.
    uncertainty = all_predictions.var(
        dim=0,
        unbiased=False
    )

    return (
        mean_prediction.numpy(),
        uncertainty.numpy(),
        all_predictions.numpy()
    )