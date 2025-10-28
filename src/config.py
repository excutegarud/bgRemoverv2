import numpy as np

# NOTE: Removed logger import and log message to fix circular dependency.

CONFIG = {
    "RESIZE_DIM": (600, 600),
    # --- General ---
    "GRABCUT_ITERATIONS": 5,
    "FEATHER_AMOUNT": 15,
    # --- Segmentation Strategy Logic ---
    "SEGMENTATION_SAT_THRESHOLD": 85, # Saturation value to decide which segmentation method to use
    # --- Healthy Leaf Segmentation ---
    "HEALTHY_MIN_CONTOUR_AREA_RATIO": 0.015,
    "HEALTHY_SOLIDITY_THRESHOLD": 0.5,
    # --- Pale/Diseased Leaf Segmentation ---
    "PALE_HSV_LOWER": np.array([15, 20, 30]),
    "PALE_HSV_UPPER": np.array([95, 255, 255]),
    # --- Sky Exclusion CONFIG ---
    "SKY_EXCLUSION_THRESHOLD": 0.3, # Percentage of image height from top to check for sky
    "SKY_HSV_LOWER": np.array([90, 50, 50]), # Typical blue range for sky
    "SKY_HSV_UPPER": np.array([130, 255, 255]),
}

