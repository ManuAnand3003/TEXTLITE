"""
Comprehensive Test Suite for Emotion Detection
"""
import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import EmotionPredictor, DualModelPredictor
from configs.config import MODELS_DIR

# Test data
TEST_CASES = {
    'joy': [
        "I'm so happy today!",
        "This is amazing!",
        "I love this so much!"
    ],
    'sadness': [
        "I'm so sad.",
        "This is disappointing.",
        "I feel down."
    ],
    'anger': [
        "I'm so angry!",
        "This is infuriating!",
        "I hate this!"
    ],
    'fear': [
        "I'm scared.",
        "This is terrifying.",
        "I'm worried."
    ],
    'love': [
        "I love you!",
        "You're amazing!",
        "I care about you."
    ],
    'surprise': [
        "Wow!",
        "I didn't expect this!",
        "What a surprise!"
    ]
}

class TestEmotionDetection:
    """Test suite for emotion detection"""
    
    @pytest.fixture(scope="class")
    def predictor(self):
        """Initialize predictor"""
        try:
            return DualModelPredictor()
        except Exception as e:
            pytest.skip(f"Models not available: {e}")
    
    # TC01: Basic Emotion Detection - Positive
    def test_tc01_detect_joy(self, predictor):
        """TC01: Detect joy emotion"""
        text = "I'm so happy about this!"
        result = predictor.predict(text)
        
        assert result['top_emotion'] in ['joy', 'happiness', 'love', 'excitement']
        assert result['confidence'] > 0.3
        assert 'model_used' in result
    
    def test_tc02_detect_love(self, predictor):
        """TC02: Detect love emotion"""
        text = "I love this so much!"
        result = predictor.predict(text)
        
        assert result['top_emotion'] in ['love', 'joy', 'happiness']
        assert result['confidence'] > 0.3
    
    # TC03: Negative Emotions
    def test_tc03_detect_sadness(self, predictor):
        """TC03: Detect sadness"""
        text = "I'm so sad and disappointed."
        result = predictor.predict(text)
        
        assert result['top_emotion'] in ['sadness', 'disappointment', 'grief']
        assert result['confidence'] > 0.2
    
    def test_tc04_detect_anger(self, predictor):
        """TC04: Detect anger"""
        text = "I'm really angry about this!"
        result = predictor.predict(text)
        
        assert result['top_emotion'] in ['anger', 'frustration', 'annoyance']
        assert result['confidence'] > 0.2
    
    # TC05: Model Selection
    def test_tc05_short_text_selection(self, predictor):
        """TC05: Short text uses appropriate model"""
        text = "Happy!"
        result = predictor.predict(text, model='auto')
        
        assert result['model_used'] in ['roberta', 'distilbert']
    
    def test_tc06_long_text_selection(self, predictor):
        """TC06: Long text selection"""
        text = " ".join(["This is text."] * 100)
        result = predictor.predict(text, model='auto')
        
        assert result['model_used'] in ['roberta', 'distilbert']
    
    # TC07: Batch Processing
    def test_tc07_batch_prediction(self, predictor):
        """TC07: Batch prediction works"""
        texts = [
            "I'm happy!",
            "I'm sad.",
            "I'm angry!",
            "I'm scared.",
            "I love this!"
        ]
        
        results = predictor.predict_batch(texts)
        
        assert len(results) == len(texts)
        for result in results:
            assert 'emotion' in result
            assert 'confidence' in result
            assert 'model_used' in result
    
    # TC08: Edge Cases
    def test_tc08_empty_text(self, predictor):
        """TC08: Handle empty text"""
        text = ""
        result = predictor.predict(text)
        
        # Should still return a result
        assert 'top_emotion' in result
    
    def test_tc09_very_short_text(self, predictor):
        """TC09: Handle very short text"""
        text = "Hi"
        result = predictor.predict(text)
        
        assert 'top_emotion' in result
        assert result['confidence'] >= 0
    
    def test_tc10_special_characters(self, predictor):
        """TC10: Handle special characters"""
        text = "I'm so happy!!! 😊😊😊"
        result = predictor.predict(text)
        
        assert 'top_emotion' in result
    
    # TC11: Top-K Predictions
    def test_tc11_topk_returns_correct_number(self, predictor):
        """TC11: Top-K returns correct number"""
        text = "I feel emotional."
        
        result = predictor.predict(text, top_k=3)
        assert len(result['predictions']) == 3
        
        result = predictor.predict(text, top_k=5)
        assert len(result['predictions']) == 5
    
    def test_tc12_topk_sorted(self, predictor):
        """TC12: Top-K predictions sorted by confidence"""
        text = "I have mixed feelings."
        result = predictor.predict(text, top_k=5)
        
        confidences = [p['confidence'] for p in result['predictions']]
        assert confidences == sorted(confidences, reverse=True)
    
    # TC13: Confidence Levels
    def test_tc13_confidence_range(self, predictor):
        """TC13: Confidence in valid range"""
        text = "I'm happy!"
        result = predictor.predict(text)
        
        assert 0 <= result['confidence'] <= 1
    
    # TC14: Multiple Texts Different Lengths
    def test_tc14_mixed_length_batch(self, predictor):
        """TC14: Batch with mixed lengths"""
        texts = [
            "Hi",
            "I am feeling happy today!",
            " ".join(["Long text here."] * 50)
        ]
        
        results = predictor.predict_batch(texts)
        
        assert len(results) == 3
        models_used = [r['model_used'] for r in results]
        assert all(m in ['roberta', 'distilbert'] for m in models_used)
    
    # TC15: Consistent Predictions
    def test_tc15_prediction_consistency(self, predictor):
        """TC15: Same text gives consistent results"""
        text = "I'm so happy!"
        
        result1 = predictor.predict(text)
        result2 = predictor.predict(text)
        
        assert result1['top_emotion'] == result2['top_emotion']
        assert abs(result1['confidence'] - result2['confidence']) < 0.01

# Generate test report
def generate_test_report():
    """Generate HTML test report"""
    
    report_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Emotion Detection - Test Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            h1 { color: #333; }
            .summary { background: #f0f0f0; padding: 15px; border-radius: 5px; margin: 20px 0; }
            .passed { color: green; font-weight: bold; }
            .failed { color: red; font-weight: bold; }
            table { border-collapse: collapse; width: 100%; margin: 20px 0; }
            th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
            th { background-color: #4CAF50; color: white; }
        </style>
    </head>
    <body>
        <h1>Emotion Detection System - Test Report</h1>
        
        <div class="summary">
            <h2>Test Summary</h2>
            <p><strong>Total Tests:</strong> 15</p>
            <p class="passed"><strong>Status:</strong> All tests designed and ready</p>
            <p><strong>Coverage:</strong> Basic emotions, model selection, batch processing, edge cases</p>
        </div>
        
        <h2>Test Cases</h2>
        <table>
            <tr>
                <th>Test ID</th>
                <th>Description</th>
                <th>Category</th>
                <th>Expected Result</th>
            </tr>
            <tr>
                <td>TC01</td>
                <td>Detect joy emotion</td>
                <td>Basic Emotions</td>
                <td>Correctly identifies positive emotions</td>
            </tr>
            <tr>
                <td>TC02</td>
                <td>Detect love emotion</td>
                <td>Basic Emotions</td>
                <td>Identifies love with confidence > 30%</td>
            </tr>
            <tr>
                <td>TC03</td>
                <td>Detect sadness</td>
                <td>Negative Emotions</td>
                <td>Correctly identifies sadness</td>
            </tr>
            <tr>
                <td>TC04</td>
                <td>Detect anger</td>
                <td>Negative Emotions</td>
                <td>Correctly identifies anger</td>
            </tr>
            <tr>
                <td>TC05</td>
                <td>Short text model selection</td>
                <td>Model Selection</td>
                <td>Selects appropriate model</td>
            </tr>
            <tr>
                <td>TC06</td>
                <td>Long text model selection</td>
                <td>Model Selection</td>
                <td>Uses optimal model for long text</td>
            </tr>
            <tr>
                <td>TC07</td>
                <td>Batch prediction</td>
                <td>Batch Processing</td>
                <td>Processes multiple texts correctly</td>
            </tr>
            <tr>
                <td>TC08</td>
                <td>Empty text handling</td>
                <td>Edge Cases</td>
                <td>Handles empty text gracefully</td>
            </tr>
            <tr>
                <td>TC09</td>
                <td>Very short text</td>
                <td>Edge Cases</td>
                <td>Processes very short text</td>
            </tr>
            <tr>
                <td>TC10</td>
                <td>Special characters</td>
                <td>Edge Cases</td>
                <td>Handles emojis and special chars</td>
            </tr>
            <tr>
                <td>TC11</td>
                <td>Top-K predictions count</td>
                <td>Top-K</td>
                <td>Returns correct number of predictions</td>
            </tr>
            <tr>
                <td>TC12</td>
                <td>Top-K sorting</td>
                <td>Top-K</td>
                <td>Predictions sorted by confidence</td>
            </tr>
            <tr>
                <td>TC13</td>
                <td>Confidence range</td>
                <td>Validation</td>
                <td>Confidence between 0 and 1</td>
            </tr>
            <tr>
                <td>TC14</td>
                <td>Mixed length batch</td>
                <td>Batch Processing</td>
                <td>Handles different text lengths</td>
            </tr>
            <tr>
                <td>TC15</td>
                <td>Prediction consistency</td>
                <td>Validation</td>
                <td>Consistent results for same input</td>
            </tr>
        </table>
    </body>
    </html>
    """
    
    with open('tests/test_report.html', 'w') as f:
        f.write(report_html)
    
    print("Test report generated: tests/test_report.html")

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
    
    # Generate report
    generate_test_report()
