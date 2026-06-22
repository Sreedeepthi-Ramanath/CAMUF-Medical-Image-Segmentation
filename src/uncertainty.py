import torch
import numpy as np


def enable_dropout(model):
    """
    Keep dropout active during inference.
    """
    for module in model.modules():
        if module.__class__.__name__.startswith("Dropout"):
            module.train()


def mc_dropout_prediction(model, image_tensor, device, num_samples=30):
    """
    Runs MC Dropout inference.

    image_tensor shape: [1, 1, 128, 128]
    """

    model.eval()
    enable_dropout(model)

    predictions = []

    with torch.no_grad():
        for _ in range(num_samples):
            output = model(image_tensor.to(device))
            prob = torch.sigmoid(output)
            predictions.append(prob.cpu().numpy())

    predictions = np.array(predictions)

    mean_prediction = predictions.mean(axis=0)
    uncertainty_map = predictions.var(axis=0)

    mean_prediction = np.squeeze(mean_prediction)
    uncertainty_map = np.squeeze(uncertainty_map)

    return mean_prediction, uncertainty_map