from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from preprocess import InscriptionPreprocessor
from recognition import AncientTamilRecognizer
import shutil
import os

app = FastAPI(title="Tamil Inscription Digital Twin AI API")

# Allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

preprocessor = InscriptionPreprocessor()
recognizer = AncientTamilRecognizer()

# Ensure temp directory exists for uploads
os.makedirs("temp", exist_ok=True)

@app.get("/")
def read_root():
    return {"message": "Digital Twin AI Engine is Running"}

@app.post("/analyze/")
async def analyze_inscription(file: UploadFile = File(...)):
    """
    End-to-end endpoint for uploaded stone inscription image:
    1. Saves the uploaded image to disk.
    2. Applies OpenCV Bilateral & Morphological denoising.
    3. Runs real PyTorch EfficientNet-B0 inference on the image.
    4. Computes character contours & classification confidence.
    """
    file_path = f"temp/{file.filename}"
    
    # 1. Save uploaded image
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # 2. Run full inscription segmentation + per-character TTA inference
        res = recognizer.segment_and_recognize(file_path)
        char_count = res.get("char_count", recognizer.localize_characters(file_path))

        return {
            "status": "success",
            "metadata": {
                "characters_detected":  char_count,
                "original_filename":    file.filename,
                "confidence":           res.get("confidence", "0%"),
                "avg_confidence":       res.get("avg_confidence", res.get("confidence", "0%")),
                "predicted_class":      res.get("predicted_class", "?"),
                "lines_detected":       len(res.get("lines", [])),
            },
            "results": {
                "tamil_text":           res.get("tamil_text"),
                "transliteration":      res.get("transliteration", ""),
                "english_translation":  res.get("english_translation"),
                "confidence":           res.get("confidence", "0%"),
                "lines":                res.get("lines", []),
                "characters":           res.get("characters", []),
            }
        }
        
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return {"status": "error", "message": str(e)}

# To run the server locally:
# python -m uvicorn main:app --reload

