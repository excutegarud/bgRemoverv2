import cv2
import numpy as np
from src.config import CONFIG
from src.logger import logger # <-- This line changed

def segment_healthy_leaf(img):
    """
    Segmentation strategy for healthy (high saturation) leaves.
    Uses Canny edge detection and contour analysis.
    """
    try:
        h, w = img.shape[:2]
        img_area = h * w
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian Blur
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # Canny Edge Detection
        edged = cv2.Canny(blurred, 50, 150)
        
        # Dilate to close gaps
        dilated = cv2.dilate(edged, None, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            logger.warning("Healthy segment: No contours found.")
            return None, "HealthySegment (No contours)"
            
        # Find the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Check if largest contour is big enough
        min_area = img_area * CONFIG["HEALTHY_MIN_CONTOUR_AREA_RATIO"]
        if cv2.contourArea(largest_contour) < min_area:
            logger.warning("Healthy segment: Largest contour too small.")
            return None, "HealthySegment (Contour too small)"
            
        # Create a blank mask and draw the filled largest contour
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        
        logger.info("Healthy leaf segmentation applied.")
        return mask, "HealthySegment (Canny/Contour)"
        
    except Exception as e:
        logger.error(f"Error in segment_healthy_leaf: {e}", exc_info=True)
        return None, f"HealthySegment Error: {e}"

def segment_pale_leaf(img):
    """
    Segmentation strategy for pale/diseased (low saturation) leaves.
    Uses HSV color thresholding.
    """
    try:
        h, w = img.shape[:2]
        
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Create mask based on configured HSV range
        mask = cv2.inRange(hsv, CONFIG["PALE_HSV_LOWER"], CONFIG["PALE_HSV_UPPER"])
        
        # Morphological operations to clean up mask
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        if np.count_nonzero(mask) == 0:
            logger.warning("Pale segment: No pixels found in HSV range.")
            return None, "PaleSegment (No pixels in range)"
            
        logger.info("Pale leaf segmentation applied.")
        return mask, "PaleSegment (HSV)"
        
    except Exception as e:
        logger.error(f"Error in segment_pale_leaf: {e}", exc_info=True)
        return None, f"PaleSegment Error: {e}"

