"""
FastAPI Application for Emotion Detection
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import DualModelPredictor
from configs.config import API_HOST, API_PORT

# Initialize app
app = FastAPI(
    title="Emotion Detection API",
    description="Detect emotions from text using transformer models",
    version="1.0.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor
predictor = None

# Request models
class PredictRequest(BaseModel):
    text: str
    model: Optional[str] = 'auto'
    top_k: Optional[int] = 3

class BatchPredictRequest(BaseModel):
    texts: List[str]
    batch_size: Optional[int] = 32

# Response models
class PredictionResult(BaseModel):
    text: str
    top_emotion: str
    confidence: float
    predictions: List[dict]
    model_used: str

class BatchPredictionResult(BaseModel):
    results: List[dict]
    total: int

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    global predictor
    
    try:
        print("Loading models...")
        predictor = DualModelPredictor()
        print("Models loaded successfully!")
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Make sure models are trained first: python src/model_training.py")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Emotion Detection API",
        "version": "1.0.0",
        "endpoints": {
            "docs": "/docs",
            "predict": "/predict",
            "batch": "/predict/batch",
            "health": "/health"
        }
    }

@app.get("/health")
async def health():
    """Health check"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    return {
        "status": "healthy",
        "models": ["roberta", "distilbert"]
    }

@app.post("/predict", response_model=PredictionResult)
async def predict(request: PredictRequest):
    """
    Predict emotion for a single text
    
    - **text**: Text to analyze
    - **model**: Model to use ('roberta', 'distilbert', or 'auto')
    - **top_k**: Number of top predictions to return
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        result = predictor.predict(
            text=request.text,
            model=request.model,
            top_k=request.top_k
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=BatchPredictionResult)
async def predict_batch(request: BatchPredictRequest):
    """
    Predict emotions for multiple texts
    
    - **texts**: List of texts to analyze
    - **batch_size**: Batch size for processing
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        results = predictor.predict_batch(
            texts=request.texts,
            batch_size=request.batch_size
        )
        
        return {
            "results": results,
            "total": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/emotions")
async def list_emotions():
    """Get list of detectable emotions"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    return {
        "emotions": list(predictor.roberta.label2id.keys()),
        "total": len(predictor.roberta.label2id)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
