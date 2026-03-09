"""
Example Usage of Emotion Detection System
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def example_basic_usage():
    """Basic usage example"""
    print("\n" + "="*60)
    print("  EXAMPLE 1: Basic Usage")
    print("="*60 + "\n")
    
    from src.inference import DualModelPredictor
    
    # Initialize predictor
    print("Loading models...")
    predictor = DualModelPredictor()
    print("✓ Models loaded!\n")
    
    # Single prediction
    text = "I'm so happy about this amazing news!"
    print(f"Text: {text}")
    
    result = predictor.predict(text)
    
    print(f"\nPrediction:")
    print(f"  Emotion: {result['top_emotion']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Model: {result['model_used']}")
    
    print(f"\nTop 3 predictions:")
    for i, pred in enumerate(result['predictions'][:3], 1):
        print(f"  {i}. {pred['emotion']:15} - {pred['confidence']:.2%}")

def example_batch_processing():
    """Batch processing example"""
    print("\n" + "="*60)
    print("  EXAMPLE 2: Batch Processing")
    print("="*60 + "\n")
    
    from src.inference import DualModelPredictor
    
    predictor = DualModelPredictor()
    
    texts = [
        "I absolutely love this!",
        "This is really disappointing.",
        "I'm so angry about this situation!",
        "Wow, what a pleasant surprise!",
        "I'm worried about what might happen."
    ]
    
    print("Processing batch of texts...\n")
    results = predictor.predict_batch(texts)
    
    print("Results:")
    print(f"{'Text':<40} {'Emotion':<15} {'Confidence':<12} {'Model'}")
    print("-" * 85)
    
    for r in results:
        text_short = r['text'][:37] + "..." if len(r['text']) > 40 else r['text']
        print(f"{text_short:<40} {r['emotion']:<15} {r['confidence']:<12.2%} {r['model_used']}")

def example_model_comparison():
    """Model comparison example"""
    print("\n" + "="*60)
    print("  EXAMPLE 3: Model Comparison")
    print("="*60 + "\n")
    
    from src.inference import DualModelPredictor
    
    predictor = DualModelPredictor()
    
    text = "I'm really excited about this opportunity!"
    
    print(f"Text: {text}\n")
    
    # RoBERTa prediction
    print("RoBERTa prediction:")
    roberta_result = predictor.predict(text, model='roberta')
    print(f"  Emotion: {roberta_result['top_emotion']}")
    print(f"  Confidence: {roberta_result['confidence']:.2%}\n")
    
    # DistilBERT prediction
    print("DistilBERT prediction:")
    distilbert_result = predictor.predict(text, model='distilbert')
    print(f"  Emotion: {distilbert_result['top_emotion']}")
    print(f"  Confidence: {distilbert_result['confidence']:.2%}\n")
    
    # Comparison
    if roberta_result['top_emotion'] == distilbert_result['top_emotion']:
        print(f"✓ Both models agree: {roberta_result['top_emotion']}")
    else:
        print(f"✗ Models disagree:")
        print(f"  RoBERTa: {roberta_result['top_emotion']}")
        print(f"  DistilBERT: {distilbert_result['top_emotion']}")

def main():
    """Run all examples"""
    
    print("\n" + "#"*60)
    print("  EMOTION DETECTION SYSTEM - EXAMPLES")
    print("#"*60)
    
    try:
        # Example 1
        example_basic_usage()
        input("\nPress Enter to continue...")
        
        # Example 2
        example_batch_processing()
        input("\nPress Enter to continue...")
        
        # Example 3
        example_model_comparison()
        
        print("\n" + "="*60)
        print("  Examples Complete!")
        print("="*60 + "\n")
        
    except FileNotFoundError:
        print("\n❌ Error: Models not found!")
        print("\nPlease train the models first:")
        print("  python src/model_training.py")
        print("\nThis will create the trained models in the models/ directory.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you have:")
        print("  1. Installed dependencies: pip install -r requirements.txt")
        print("  2. Prepared data: python src/data_preparation.py")
        print("  3. Trained models: python src/model_training.py")

if __name__ == "__main__":
    main()
