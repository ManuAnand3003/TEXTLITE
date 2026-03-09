"""
Configuration for Emotion Detection System
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# All possible emotions
EMOTIONS = [
    'joy', 'sadness', 'anger', 'fear', 'love', 'surprise',
    'neutral', 'disgust', 'excitement', 'disappointment',
    'hope', 'anxiety', 'relief', 'gratitude', 'pride',
    'confusion', 'frustration', 'boredom', 'interest', 'shame'
]

# Better training settings
ROBERTA_CONFIG = {
    'model_name': 'roberta-base',
    'max_length': 128,
    'batch_size': 32,  # Increased from 16 (use GPU memory)
    'learning_rate': 2e-5,
    'epochs': 5
}

DISTILBERT_CONFIG = {
    'model_name': 'distilbert-base-uncased',
    'max_length': 128,
    'batch_size': 64,  # Increased from 32 (use GPU memory)
    'learning_rate': 3e-5,
    'epochs': 5
}

API_HOST = "0.0.0.0"
API_PORT = 8000