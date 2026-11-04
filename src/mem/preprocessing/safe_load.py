import numpy as np
from PIL import Image
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from mem.utils.safety import fail_closed

def safe_load_image(path: Path, max_pixels: int = 100_000_000) -> Optional[Image.Image]:
    """
    Safely loads an image, protecting against decompression bombs and corrupted files.
    """
    try:
        # Set PIL limit to prevent decompression bombs
        Image.MAX_IMAGE_PIXELS = max_pixels

        with Image.open(path) as img:
            img.load() # Force load to detect corruption early
            return img.convert("RGB")
    except Exception as e:
        logging.error(f"Failed to safely load image {path}: {e}")
        return None

def validate_image_dimensions(img: Image.Image, min_dim: int = 32, max_dim: int = 10000) -> bool:
    """Ensures image is within acceptable research dimensions."""
    w, h = img.size
    if w < min_dim or h < min_dim or w > max_dim or h > max_dim:
        return False
    return True

def validate_channels(img: Image.Image) -> bool:
    """Ensures image is RGB."""
    return img.mode == "RGB"
