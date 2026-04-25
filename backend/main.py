from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
from fastapi.middleware.cors import CORSMiddleware

# Initialize our API App
app = FastAPI(
    title="Fake News Detector API",
    description="An AI-powered API that determines if news is real or fake.",
    version="1.0.0"
)

# Allow our Frontend to talk to this API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace "*" with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# STEP 1: LOAD THE AI MODEL
# ==========================================
# We load the files we saved during the ML Pipeline phase.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(BASE_DIR, '..', 'ml_pipeline')

try:
    print("Loading AI Model and Vectorizer...")
    model = joblib.load(os.path.join(ML_DIR, 'model.joblib'))
    vectorizer = joblib.load(os.path.join(ML_DIR, 'vectorizer.joblib'))
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    vectorizer = None

# ==========================================
# STEP 2: DEFINE THE DATA STRUCTURE
# ==========================================
# This tells our API exactly what kind of data to expect from the user.
class NewsRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float

# ==========================================
# STEP 3: CREATE THE ENDPOINTS (ROUTES)
# ==========================================

@app.get("/")
def read_root():
    return {"message": "Welcome to the Fake News Detector AI API. Send a POST request to /predict."}

@app.post("/predict", response_model=PredictionResponse)
def predict_news(request: NewsRequest):
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="AI Model is not loaded. Train the model first.")
    
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Please provide some text to analyze.")

    # 1. Convert the input text into numbers using our Vectorizer
    transformed_text = vectorizer.transform([request.text])
    
    # 2. Ask the model to predict (REAL or FAKE)
    prediction = model.predict(transformed_text)[0]
    
    # 3. Calculate how confident the model is (using distance from the decision boundary)
    # The SGDClassifier uses decision_function for confidence. We convert it to a probability-like score.
    decision = model.decision_function(transformed_text)[0]
    # Simple conversion: absolute value mapped roughly to a 50-100% scale
    # (Higher absolute value = more confident)
    confidence = min(0.5 + (abs(decision) / 2), 0.99) * 100 
    
    return {
        "prediction": prediction,
        "confidence": round(confidence, 2)
    }

# How to run this file:
# uvicorn main:app --reload
