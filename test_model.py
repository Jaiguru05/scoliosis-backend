import torch

from anglenet_models.anglenet import AngleNet, CBAM

device = torch.device("cpu")

print("Loading model...")

model = torch.load(
    "anglenet_full.pth",
    map_location=device,
    weights_only=False
)

print("✅ MODEL LOADED SUCCESSFULLY")

print(type(model))