import torch

# IMPORT MODEL CLASS
from anglenet_models.anglenet import AngleNet, CBAM

# ============================================================
# LOAD FULL MODEL
# ============================================================

model = torch.load(
    "anglenet_full.pth",
    map_location="cpu",
    weights_only=False
)

# ============================================================
# SAVE ONLY WEIGHTS
# ============================================================

torch.save(
    model.state_dict(),
    "anglenet_weights.pth"
)

print("✅ Weights saved successfully")