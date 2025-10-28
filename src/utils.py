import cv2
import numpy as np
from src.logger import logger # <-- This line changed

def fill_holes(mask):
    """
    Fills holes in a binary mask.
    Finds all contours and draws the ones that are not the external contour.
    """
    try:
        # Find contours
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create an output mask to draw filled contours
        filled_mask = np.zeros_like(mask)
        
        # Iterate through contours and fill them
        if hierarchy is not None:
            for i in range(len(contours)):
                # We fill all contours, including external and internal
                cv2.drawContours(filled_mask, [contours[i]], 0, 255, -1)
                
        # The main issue is often small noise. A simpler approach is just to fill.
        # A more robust "hole fill" finds the *external* contour and fills everything inside it.
        
        # Let's try a simpler, more direct hole filling
        despeckled = mask.copy()
        
        # Find all contours
        contours, _ = cv2.findContours(despeckled, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        # Iterate contours and fill them
        for cnt in contours:
            cv2.drawContours(despeckled, [cnt], 0, 255, -1)
            
        logger.info("Hole fill applied.")
        return despeckled

    except Exception as e:
        logger.error(f"Error in fill_holes: {e}", exc_info=True)
        return mask # Return original mask on error

