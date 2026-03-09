"""
Inference Engine for Emotion Detection
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import MODELS_DIR

class EmotionPredictor:
    """Emotion prediction class"""
    
    def __init__(self, model_path, device=None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to model directory
            device: Device to use (cuda/cpu)
        """
        self.model_path = Path(model_path)
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading model from {model_path}...")
        print(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Load label mapping
        with open(self.model_path / "label_mapping.json", 'r') as f:
            label_mapping = json.load(f)
        
        self.id2label = {int(k): v for k, v in label_mapping['id2label'].items()}
        self.label2id = label_mapping['label2id']
        
        print(f"Model loaded! {len(self.id2label)} emotions")
    
    def predict(self, text, top_k=3):
        """
        Predict emotion for text
        
        Args:
            text: Input text
            top_k: Number of top predictions to return
            
        Returns:
            dict with predictions
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=128,
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=1)
        
        # Get top-k predictions
        probs = probs.cpu().numpy()[0]
        top_k_idx = probs.argsort()[-top_k:][::-1]
        
        predictions = []
        for idx in top_k_idx:
            predictions.append({
                'emotion': self.id2label[idx],
                'confidence': float(probs[idx])
            })
        
        return {
            'text': text,
            'predictions': predictions,
            'top_emotion': predictions[0]['emotion'],
            'confidence': predictions[0]['confidence']
        }
    
    def predict_batch(self, texts, batch_size=32):
        """
        Predict emotions for multiple texts
        
        Args:
            texts: List of texts
            batch_size: Batch size
            
        Returns:
            list of predictions
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                truncation=True,
                max_length=128,
                padding=True
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = F.softmax(logits, dim=1)
            
            probs = probs.cpu().numpy()
            
            # Process each prediction
            for j, text in enumerate(batch_texts):
                pred_idx = probs[j].argmax()
                results.append({
                    'text': text,
                    'emotion': self.id2label[pred_idx],
                    'confidence': float(probs[j][pred_idx])
                })
        
        return results

class DualModelPredictor:
    """Predictor using both RoBERTa and DistilBERT"""
    
    def __init__(self):
        """Initialize both models"""
        print("Initializing dual model predictor...")
        
        self.roberta = EmotionPredictor(MODELS_DIR / "roberta")
        self.distilbert = EmotionPredictor(MODELS_DIR / "distilbert")
        
        print("Both models loaded!")
    
    def predict(self, text, model='auto', top_k=3):
        """
        Predict using specified model
        
        Args:
            text: Input text
            model: 'roberta', 'distilbert', or 'auto' (chooses based on length)
            top_k: Number of top predictions
            
        Returns:
            dict with predictions
        """
        # Auto-select model based on text length
        if model == 'auto':
            word_count = len(text.split())
            model = 'distilbert' if word_count > 50 else 'roberta'
        
        # Predict
        if model == 'roberta':
            result = self.roberta.predict(text, top_k)
        else:
            result = self.distilbert.predict(text, top_k)
        
        result['model_used'] = model
        return result
    
    def predict_batch(self, texts, batch_size=32):
        """Predict batch using optimal model selection"""
        results = []
        
        # Separate by length
        short_texts = []
        long_texts = []
        text_indices = []
        
        for i, text in enumerate(texts):
            word_count = len(text.split())
            if word_count > 50:
                long_texts.append(text)
                text_indices.append(('distilbert', len(long_texts) - 1))
            else:
                short_texts.append(text)
                text_indices.append(('roberta', len(short_texts) - 1))
        
        # Predict with each model
        roberta_results = self.roberta.predict_batch(short_texts, batch_size) if short_texts else []
        distilbert_results = self.distilbert.predict_batch(long_texts, batch_size) if long_texts else []
        
        # Combine in original order
        for model, idx in text_indices:
            if model == 'roberta':
                result = roberta_results[idx]
            else:
                result = distilbert_results[idx]
            
            result['model_used'] = model
            results.append(result)
        
        return results

if __name__ == "__main__":
    # Test predictor
    print("Testing EmotionPredictor...")
    
    predictor = DualModelPredictor()
    
    test_texts = [
        "I am so happy today!",
        "This is terrible and sad.",
        "I'm really angry about this!",
        "Wow, what a surprise!",
        "I love this so much!"
    ]
    
    print("\nSingle predictions:")
    for text in test_texts:
        result = predictor.predict(text)
        print(f"\nText: {text}")
        print(f"Emotion: {result['top_emotion']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Model: {result['model_used']}")
    
    print("\n\nBatch prediction:")
    batch_results = predictor.predict_batch(test_texts)
    for r in batch_results:
        print(f"{r['emotion']:15} ({r['confidence']:.0%}) - {r['text'][:40]}")
