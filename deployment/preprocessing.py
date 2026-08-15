"""
Deterministic Image Preprocessing for ConvNeXt-Small Production Inference.

Reuses the exact validated preprocessing pipeline from the evaluation module:
Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
"""

import io
from typing import Tuple, Union

from PIL import Image, UnidentifiedImageError
import torch
import torchvision.transforms as transforms

from deployment.config import (
    IMAGE_SIZE,
    MAX_UPLOAD_SIZE_BYTES,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    SUPPORTED_IMAGE_FORMATS,
)


def get_inference_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """
    Construct exact deterministic evaluation transform pipeline.
    Zero random augmentations.
    """
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZATION_MEAN, std=NORMALIZATION_STD),
    ])


def validate_and_preprocess_image(
    image_bytes: bytes,
    transform: transforms.Compose,
) -> torch.Tensor:
    """
    Validate raw image bytes in memory and transform into model-ready tensor [1, 3, 224, 224].

    Args:
        image_bytes: Raw binary image data.
        transform: Compiled torchvision transform pipeline.

    Returns:
        torch.Tensor of shape [1, 3, 224, 224] with dtype torch.float32.

    Raises:
        ValueError: If file is empty, exceeds max size, or is corrupted.
    """
    if not image_bytes or len(image_bytes) == 0:
        raise ValueError("Uploaded file is empty.")

    if len(image_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError(f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB).")

    try:
        # Open in memory and verify integrity
        with Image.open(io.BytesIO(image_bytes)) as img:
            # Check format
            fmt = str(img.format).upper() if img.format else "UNKNOWN"
            if fmt not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError(f"Unsupported image format '{fmt}'. Allowed formats: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}")

            # Verify image structure
            img.verify()

        # Reopen for actual RGB conversion and processing (as verify() invalidates file pointer in PIL)
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            tensor = transform(img)

        # Ensure batch dimension: [3, 224, 224] -> [1, 3, 224, 224]
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        # Check for non-finite values
        if torch.isnan(tensor).any() or torch.isinf(tensor).any():
            raise ValueError("Preprocessed image contains non-finite values (NaN/Inf).")

        return tensor

    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Invalid or corrupted image data: {exc}") from exc
