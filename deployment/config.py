"""
Centralized Configuration for ConvNeXt-Small Production FastAPI Deployment.
"""

from pathlib import Path
from typing import List, Sequence

# Model & Checkpoint Configuration
DEFAULT_CONFIG_PATH = Path("configs/convnext_small.yaml")
DEFAULT_CHECKPOINT_PATH = Path("checkpoints/convnext_small/best_model.pt")
DEFAULT_CLASS_MAPPING_PATH = Path("results/convnext_small/class_to_idx.json")

MODEL_NAME = "convnext_small"
EXPECTED_NUM_CLASSES = 38
IMAGE_SIZE = 224
CHANNELS = 3

# Preprocessing Normalization Constants (Validated from existing project pipeline)
NORMALIZATION_MEAN: Sequence[float] = [0.485, 0.456, 0.406]
NORMALIZATION_STD: Sequence[float] = [0.229, 0.224, 0.225]

# Upload & File Constraints
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB limit
SUPPORTED_IMAGE_FORMATS = {"JPEG", "JPG", "PNG", "BMP", "WEBP"}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# CORS Configuration
# Note: Wildcard CORS is disabled by default for production security.
ALLOWED_CORS_ORIGINS: List[str] = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
