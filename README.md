# 🎭 Emotion Detection System

A professional, production-ready emotion detection system using state-of-the-art transformer models (RoBERTa & DistilBERT).

## 🌟 Features

- **Dual-Model Architecture**: RoBERTa for accuracy + DistilBERT for speed
- **20+ Emotions**: Joy, sadness, anger, fear, love, surprise, and more
- **Smart Model Selection**: Automatically chooses optimal model based on text length
- **REST API**: Complete FastAPI backend
- **Web Interface**: Beautiful Streamlit frontend
- **Batch Processing**: Efficient processing of multiple texts
- **Comprehensive Tests**: 15+ test cases covering all features

## 📋 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd emotion-detection-project

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### 2. Prepare Data

```bash
python src/data_preparation.py
```

This will:
- Download emotion datasets
- Preprocess text
- Create train/val/test splits
- Save to `data/processed/`

### 3. Train Models

```bash
python src/model_training.py
```

This will train both models:
- **RoBERTa**: ~30-60 minutes on CPU, ~10 minutes on GPU
- **DistilBERT**: ~15-30 minutes on CPU, ~5 minutes on GPU

### 4. Run the Application

**Start API Server:**
```bash
python src/api.py
```

**Start Web Interface** (in another terminal):
```bash
streamlit run frontend/app.py
```

Then open:
- **Web UI**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

## 🎯 Usage

### Python API

```python
from src.inference import DualModelPredictor

# Initialize predictor
predictor = DualModelPredictor()

# Single prediction
result = predictor.predict("I'm so happy!")
print(f"Emotion: {result['top_emotion']}")
print(f"Confidence: {result['confidence']:.2%}")

# Batch prediction
texts = ["I'm happy!", "I'm sad.", "I'm angry!"]
results = predictor.predict_batch(texts)
```

### REST API

```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so happy!", "top_k": 3}'

# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Happy text", "Sad text"]}'
```

### Web Interface

1. Open http://localhost:8501
2. Choose mode:
   - **Single Text**: Analyze one text
   - **Batch Analysis**: Process multiple texts
   - **Model Comparison**: Compare RoBERTa vs DistilBERT
3. Enter text and click Analyze

## 🧪 Testing

Run all tests:

```bash
pytest tests/test_suite.py -v
```

Generate test report:

```bash
python tests/test_suite.py
# Opens tests/test_report.html
```

## 📁 Project Structure

```
emotion-detection-project/
├── src/
│   ├── data_preparation.py    # Data loading and preprocessing
│   ├── model_training.py      # Train both models
│   ├── inference.py           # Prediction engine
│   └── api.py                 # FastAPI server
├── frontend/
│   └── app.py                 # Streamlit interface
├── tests/
│   └── test_suite.py          # Comprehensive tests
├── configs/
│   └── config.py              # Configuration
├── data/
│   ├── raw/                   # Raw datasets
│   └── processed/             # Processed data
├── models/
│   ├── roberta/               # RoBERTa model
│   └── distilbert/            # DistilBERT model
└── docs/
    └── DOCUMENTATION.md       # Full documentation
```

## 📊 Performance

| Model | Accuracy | Speed | Best For |
|-------|----------|-------|----------|
| **RoBERTa** | 85-90% | 100-200ms | High accuracy |
| **DistilBERT** | 80-85% | 30-50ms | High speed |

## 🔧 Configuration

Edit `configs/config.py` to customize:

```python
# Model settings
ROBERTA_CONFIG = {
    'model_name': 'roberta-base',
    'batch_size': 16,
    'learning_rate': 2e-5,
    'epochs': 3
}

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000
```

## 📝 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/predict` | POST | Single text prediction |
| `/predict/batch` | POST | Batch prediction |
| `/emotions` | GET | List emotions |

Full API documentation: http://localhost:8000/docs

## 🎓 Requirements

- Python 3.8+
- 8GB+ RAM
- GPU recommended but not required
- Internet connection (for data download)

## 🤝 Support

For issues:
1. Check `docs/DOCUMENTATION.md`
2. Review test cases in `tests/test_suite.py`
3. See API docs at http://localhost:8000/docs

## 📄 License

MIT License - See LICENSE file

## 🙏 Acknowledgments

- Hugging Face for transformers
- Emotion dataset creators
- FastAPI and Streamlit teams

---

**Made with ❤️ using Python, PyTorch, and Transformers**
