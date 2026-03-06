import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PRIMARY_MODEL = "esm2_650m"
FALLBACK_MODEL = "esm2_150m"
EMERGENCY_MODEL = "esm2_8m"