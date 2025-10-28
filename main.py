import cv2
import numpy as np
import io
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse

# Import our project-specific modules
from src.remover import bgRemover
from src.logger import logger # <-- This line changed

# --- Application Setup ---
app = FastAPI(
    title="Background Remover API",
    description="Upload an image to remove the background.",
    version="1.0.0"
)

# Instantiate our remover class ONCE when the app starts.
try:
    remover_instance = bgRemover()
    logger.info("bgRemover instance created successfully.")
except Exception as e:
    logger.error(f"Failed to initialize bgRemover: {e}", exc_info=True)
    remover_instance = None

@app.on_event("startup")
async def startup_event():
    if remover_instance is None:
        logger.critical("API is starting in a FAILED state. bgRemover could not be initialized.")
    else:
        logger.info("FastAPI server started successfully.")

@app.post("/remove-background/")
async def remove_background_endpoint(file: UploadFile = File(...)):
    """
    Main API endpoint to remove the background from an uploaded image.
    
    Accepts:
    - `file`: An image file (e.g., .jpg, .png) uploaded as multipart/form-data.
    
    Returns:
    - On Success: A 200 OK response with the processed PNG image (with alpha) as the body.
                  Metadata is included in the HTTP headers (X-Process-Result, X-Data-Erased-Pct, X-Method-Used).
    - On Failure: A 500 Internal Server Error with a JSON body describing the error.
    """
    if remover_instance is None:
        return JSONResponse(
            status_code=500,
            content={"error": "Server failed to initialize bgRemover. Please check server logs."}
        )
        
    try:
        # 1. Read image bytes from the uploaded file
        contents = await file.read()
        
        # 2. Convert bytes to a NumPy array
        nparr = np.frombuffer(contents, np.uint8)
        
        # 3. Decode the NumPy array into an OpenCV image
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Could not decode image. Please upload a valid image file."}
            )

        # 4. Process the image using our class
        logger.info(f"Processing image: {file.filename} (Size: {len(contents)} bytes)")
        rgba, result, data_erased_pct, method_used = remover_instance.remove_background(img)
        
        # 5. Handle processing failure (if result is "Segmentation Failed")
        if result == "Segmentation Failed":
            logger.warning(f"Segmentation failed for {file.filename}. Method: {method_used}")
            # If segmentation fails, we still return the image, but with a fully
            # transparent alpha channel (if rgba is valid) or an error.
            if rgba is None:
                 return JSONResponse(
                    status_code=500,
                    content={
                        "error": "Critical Segmentation Failure",
                        "method_used": method_used
                    }
                )

        # 6. Encode the processed RGBA image to PNG bytes
        # We use .png because it supports the alpha channel
        success, img_encoded = cv2.imencode(".png", rgba)
        if not success:
            return JSONResponse(
                status_code=500,
                content={"error": "Failed to encode processed image to PNG."}
            )

        img_bytes = img_encoded.tobytes()

        # 7. Create custom headers for the metadata
        headers = {
            "X-Process-Result": result,
            "X-Data-Erased-Pct": str(data_erased_pct),
            "X-Method-Used": method_used
        }

        # 8. Return the image as a streaming response
        logger.info(f"Successfully processed {file.filename}. Method: {method_used}.")
        return StreamingResponse(
            io.BytesIO(img_bytes),
            media_type="image/png",
            headers=headers
        )

    except Exception as e:
        logger.error(f"Error processing file {file.filename}: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": f"An unexpected error occurred: {e}"}
        )

@app.get("/health")
async def health_check():
    """A simple health check endpoint."""
    if remover_instance is None:
        return {"status": "unhealthy", "reason": "bgRemover not initialized"}
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    # This allows running the app directly with `python main.py` for debugging
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)


