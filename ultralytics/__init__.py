# Ultralytics YOLO11 Mini (Detection & OBB Only)

__version__ = "8.3.85-mini"

import os

if not os.environ.get("OMP_NUM_THREADS"):
    os.environ["OMP_NUM_THREADS"] = "1"

from ultralytics.models import YOLO
from ultralytics.utils import ASSETS, SETTINGS

settings = SETTINGS
__all__ = ("__version__", "ASSETS", "YOLO", "settings")
