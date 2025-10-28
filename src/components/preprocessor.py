import cv2
import numpy as np
from src.config import CONFIG
from src.logger import logger # <-- This line changed

def exclude_sky(img, mask):
    """
    Identifies sky-like regions at the top of the image and removes them
    from the segmentation mask.
    """
    try:
        # Get image dimensions
        h, w = img.shape[:2]
        
        # Define the Region of Interest (ROI) at the top of the image
        check_height = int(h * CONFIG["SKY_EXCLUSION_THRESHOLD"])
        if check_height <= 0:
            return mask # Don't do anything if threshold is zero
            
        sky_roi = img[0:check_height, 0:w]
        
        # Convert ROI to HSV
        hsv_roi = cv2.cvtColor(sky_roi, cv2.COLOR_BGR2HSV)
        
        # Create a mask for "sky" colors
        sky_mask_roi = cv2.inRange(hsv_roi, CONFIG["SKY_HSV_LOWER"], CONFIG["SKY_HSV_UPPER"])
        
        # Clean up the sky mask
        kernel = np.ones((5, 5), np.uint8)
        sky_mask_roi = cv2.dilate(sky_mask_roi, kernel, iterations=2)
        
        # If we found any significant sky pixels
        if cv2.countNonZero(sky_mask_roi) > 0:
            # Create a full-sized mask for the sky
            full_sky_mask = np.zeros((h, w), dtype=np.uint8)
            full_sky_mask[0:check_height, 0:w] = sky_mask_roi
            
            # Remove the sky area from the main segmentation mask
            refined_mask = cv2.bitwise_and(mask, cv2.bitwise_not(full_sky_mask))
            
            logger.info("Sky exclusion applied.")
            return refined_mask
        else:
            logger.info("No sky detected, returning original mask.")
            return mask
            
    except Exception as e:
        logger.error(f"Error in exclude_sky: {e}", exc_info=True)
        return mask # Return original mask on error

