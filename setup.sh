#!/bin/bash

echo "========================================"
echo " EMOTION DETECTION - QUICK SETUP"
echo "========================================"
echo ""

echo "Step 1: Installing dependencies..."
echo "This may take 5-10 minutes..."
echo ""
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi

echo ""
echo "Step 2: Downloading NLTK data..."
echo ""
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"

echo ""
echo "Step 3: Preparing data..."
echo ""
python src/data_preparation.py
if [ $? -ne 0 ]; then
    echo "ERROR: Data preparation failed"
    exit 1
fi

echo ""
echo "========================================"
echo " SETUP COMPLETE!"
echo "========================================"
echo ""
echo "Next step: Train the models (this takes 30-60 minutes)"
echo "Run this command:"
echo "  python src/model_training.py"
echo ""
echo "After training, start the application:"
echo "  Terminal 1: python src/api.py"
echo "  Terminal 2: streamlit run frontend/app.py"
echo ""
