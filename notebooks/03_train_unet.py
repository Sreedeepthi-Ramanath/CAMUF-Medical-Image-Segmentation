#!/usr/bin/env python
# coding: utf-8

# In[2]:


import sys
sys.path.append("../src")

import os
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from dataset import BraTSDataset
from unet import UNet
from train import DiceBCELoss, dice_score


# In[3]:


image_dir = r"C:\Users\srite\OneDrive\Desktop\uncertainty_medical_segmentation\data\processed\images"
mask_dir = r"C:\Users\srite\OneDrive\Desktop\uncertainty_medical_segmentation\data\processed\masks"

images = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir)])
masks = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)])

train_images, val_images, train_masks, val_masks = train_test_split(
    images, masks, test_size=0.2, random_state=42
)


# In[4]:


train_dataset = BraTSDataset(train_images, train_masks)
val_dataset = BraTSDataset(val_images, val_masks)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)


# In[5]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = UNet(in_channels=1, out_channels=1).to(device)
criterion = DiceBCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 5

for epoch in range(num_epochs):
    model.train()
    train_loss = 0

    for images_batch, masks_batch in train_loader:
        images_batch = images_batch.to(device)
        masks_batch = masks_batch.to(device)

        preds = model(images_batch)
        loss = criterion(preds, masks_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    model.eval()
    val_dice = 0

    with torch.no_grad():
        for images_batch, masks_batch in val_loader:
            images_batch = images_batch.to(device)
            masks_batch = masks_batch.to(device)

            preds = model(images_batch)
            val_dice += dice_score(preds, masks_batch).item()

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Loss: {train_loss/len(train_loader):.4f} "
        f"Val Dice: {val_dice/len(val_loader):.4f}"
    )


# In[11]:


torch.save(
    model.state_dict(),
    "../results/unet_baseline.pth"
)


# In[12]:


model.eval()

image, mask = val_dataset[0]

image_tensor = torch.tensor(image).unsqueeze(0).float().to(device)

with torch.no_grad():
    pred = model(image_tensor)
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

pred = pred.squeeze().cpu().numpy()


# In[13]:


import matplotlib.pyplot as plt
plt.figure(figsize=(18,5))

plt.subplot(1,4,1)
plt.imshow(image.squeeze(), cmap="gray")
plt.title("MRI")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(mask.squeeze(), cmap="gray")
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(pred, cmap="gray")
plt.title("Prediction")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(image.squeeze(), cmap="gray")
plt.imshow(pred, alpha=0.4, cmap="jet")
plt.title("Prediction Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()


# In[2]:


import sys
sys.path.append("../src")

import torch
import matplotlib.pyplot as plt
from uncertainty import mc_dropout_prediction


# In[14]:


image, mask = val_dataset[0]

image_tensor = torch.tensor(image).unsqueeze(0).float().to(device)

mean_pred, uncertainty = mc_dropout_prediction(
    model=model,
    image_tensor=image_tensor,
    device=device,
    num_samples=30
)

binary_pred = (mean_pred > 0.5).astype("float32")


# In[15]:


plt.figure(figsize=(20,5))

plt.subplot(1,5,1)
plt.imshow(image.squeeze(), cmap="gray")
plt.title("MRI")
plt.axis("off")

plt.subplot(1,5,2)
plt.imshow(mask.squeeze(), cmap="gray")
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1,5,3)
plt.imshow(binary_pred, cmap="gray")
plt.title("Mean Prediction")
plt.axis("off")

plt.subplot(1,5,4)
plt.imshow(uncertainty, cmap="jet")
plt.title("Uncertainty Heatmap")
plt.colorbar()
plt.axis("off")

plt.subplot(1,5,5)
plt.imshow(image.squeeze(), cmap="gray")
plt.imshow(uncertainty, cmap="jet", alpha=0.5)
plt.title("Uncertainty Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()


# In[16]:


plt.savefig("../results/mc_dropout_uncertainty_example.png", dpi=300)


# In[17]:


for idx in range(5):
    image, mask = val_dataset[idx]
    image_tensor = torch.tensor(image).unsqueeze(0).float().to(device)

    mean_pred, uncertainty = mc_dropout_prediction(
        model=model,
        image_tensor=image_tensor,
        device=device,
        num_samples=30
    )

    binary_pred = (mean_pred > 0.5).astype("float32")

    plt.figure(figsize=(20,5))

    plt.subplot(1,5,1)
    plt.imshow(image.squeeze(), cmap="gray")
    plt.title("MRI")
    plt.axis("off")

    plt.subplot(1,5,2)
    plt.imshow(mask.squeeze(), cmap="gray")
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1,5,3)
    plt.imshow(binary_pred, cmap="gray")
    plt.title("Prediction")
    plt.axis("off")

    plt.subplot(1,5,4)
    plt.imshow(uncertainty, cmap="jet")
    plt.title("Uncertainty")
    plt.axis("off")

    plt.subplot(1,5,5)
    plt.imshow(image.squeeze(), cmap="gray")
    plt.imshow(uncertainty, cmap="jet", alpha=0.5)
    plt.title("Overlay")
    plt.axis("off")

    plt.show()


# In[18]:


plt.savefig("../results/uncertainty_example.png", dpi=300)


# In[19]:


print("Mean uncertainty:", uncertainty.mean())
print("Max uncertainty:", uncertainty.max())
print("Uncertainty inside tumor:", uncertainty[mask.squeeze() == 1].mean())
print("Uncertainty outside tumor:", uncertainty[mask.squeeze() == 0].mean())


# In[6]:


import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")


# In[ ]:




