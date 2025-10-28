import cv2
import numpy as np

# Import our project-specific modules
from src.config import CONFIG
from src.components.predictor import segment_pale_leaf, segment_healthy_leaf
from src.components.preprocessor import exclude_sky
from src.utils import fill_holes
from src.logger import logger  # <-- This line changed

class bgRemover:
    def __init__(self):
        """
        Initializes the bgRemover class, loading configuration.
        """
        # Store the config as an instance variable
        self.config = CONFIG
        logger.info("bgRemover class initialized.")

    def remove_background(self, img):
        """
        Main pipeline method. Analyzes the image and chooses the best segmentation strategy
        to remove the background.
        """
        try:
            orig_h, orig_w = img.shape[:2]
            # Use self.config to access parameters
            small = cv2.resize(img, self.config["RESIZE_DIM"])

            # --- Step 1: Decision Logic (call predictor) ---
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            green_mask = cv2.inRange(hsv, np.array([20, 30, 30]), np.array([100, 255, 255]))
            
            avg_saturation = 0
            if np.any(green_mask):
                avg_saturation = cv2.mean(hsv, mask=green_mask)[1]
            
            initial_mask = None
            method_used = ""

            # Choose strategy based on saturation
            if avg_saturation < self.config["SEGMENTATION_SAT_THRESHOLD"]:
                initial_mask, method_used = segment_pale_leaf(small)
            else:
                initial_mask, method_used = segment_healthy_leaf(small)
                
            # --- Handle Initial Segmentation Failure ---
            if initial_mask is None or np.count_nonzero(initial_mask) == 0:
                logger.warning("Initial segmentation failed to find any objects.")
                # Return the original image with a fully transparent alpha channel
                b, g, r = cv2.split(img)
                empty_alpha = np.zeros((orig_h, orig_w), dtype=np.uint8)
                rgba = cv2.merge([b, g, r, empty_alpha])
                return rgba, "Segmentation Failed", 100.0, method_used

            # --- Step 1.5: Pre-processing (call preprocessor) ---
            initial_mask = exclude_sky(small, initial_mask)
            method_used += " + Sky Exclusion"

            # --- Step 2: Refine mask with GrabCut ---
            try:
                bgdModel = np.zeros((1, 65), np.float64)
                fgdModel = np.zeros((1, 65), np.float64)
                rect = (0, 0, self.config["RESIZE_DIM"][0] - 1, self.config["RESIZE_DIM"][1] - 1)
                
                mask_gc = np.where(initial_mask > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype("uint8")
                
                cv2.grabCut(small, mask_gc, rect, bgdModel, fgdModel, self.config["GRABCUT_ITERATIONS"], cv2.GC_INIT_WITH_MASK)
                
                grabcut_mask = np.where((mask_gc == cv2.GC_PR_FGD) | (mask_gc == cv2.GC_FGD), 255, 0).astype("uint8")
                
                if np.count_nonzero(grabcut_mask) > np.count_nonzero(initial_mask) * 0.5:
                    final_mask = grabcut_mask
                    method_used += " + GrabCut"
                else:
                    logger.info("GrabCut result discarded (less than 50% of initial mask). Using initial mask.")
                    final_mask = initial_mask
                    
            except Exception as grabcut_error:
                logger.warning(f"GrabCut failed, reverting to initial mask. Error: {grabcut_error}")
                final_mask = initial_mask

            # --- Step 3: Post-processing (call utils) ---
            final_mask = fill_holes(final_mask)
            if "GrabCut" in method_used:
                method_used += " + Hole Fill"

            # --- Step 4: Apply final mask and return ---
            mask_orig = cv2.resize(final_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            blur_amount = self.config["FEATHER_AMOUNT"]
            if blur_amount > 0:
                if blur_amount % 2 == 0: blur_amount += 1
                mask_orig = cv2.GaussianBlur(mask_orig, (blur_amount, blur_amount), 0)
                
            b, g, r = cv2.split(img)
            rgba = cv2.merge([b, g, r, mask_orig])
            erased_pixels = np.sum(mask_orig == 0)
            data_erased_pct = 100 * erased_pixels / (orig_h * orig_w)
            result = "Success" if data_erased_pct < 99.9 else "Segmentation Failed"
            
            logger.info(f"Pipeline complete. Method: {method_used}, Result: {result}")
            return rgba, result, data_erased_pct, method_used
        
        except Exception as e:
            logger.error(f"Error in bgRemover pipeline: {e}", exc_info=True)
            # On critical error, return None to be handled by main.py
            return None, "Segmentation Failed", 100.0, f"Error: {e}"

