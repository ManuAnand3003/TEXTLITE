#!/usr/bin/env python3
"""
Quick Setup Script for Emotion Detection Project
"""
import subprocess
import sys
import os
from pathlib import Path

def run_command(cmd, description):
    """Run a command with description"""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}\n")
    
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        print(f"Output: {e.stderr}")
        return False

def main():
    """Main setup process"""
    
    print("\n" + "="*60)
    print("  EMOTION DETECTION SYSTEM - SETUP")
    print("="*60)
    
    # Check Python version
    version = sys.version_info
    print(f"\nPython version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("ERROR: Python 3.8+ required")
        return False
    
    # Create directories
    print("\n Creating directories...")
    dirs = ['data/raw', 'data/processed', 'models/roberta', 'models/distilbert', 'tests']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")
    
    # Check if venv exists
    if not Path('venv').exists():
        print("\n Virtual environment not found.")
        print("Creating virtual environment...")
        create_venv = input("Create virtual environment? (y/n): ")
        
        if create_venv.lower() == 'y':
            if not run_command(
                f"{sys.executable} -m venv venv",
                "Creating virtual environment"
            ):
                return False
    
    # Next steps
    print("\n" + "="*60)
    print("  SETUP COMPLETE!")
    print("="*60)
    
    print("\nNext steps:\n")
    
    if os.name == 'nt':  # Windows
        activate_cmd = "venv\\Scripts\\activate"
    else:
        activate_cmd = "source venv/bin/activate"
    
    print(f"1. Activate virtual environment:")
    print(f"   {activate_cmd}\n")
    
    print(f"2. Install dependencies:")
    print(f"   pip install -r requirements.txt\n")
    
    print(f"3. Download NLTK data:")
    print(f"   python -c \"import nltk; nltk.download('punkt'); nltk.download('wordnet')\"\n")
    
    print(f"4. Prepare data:")
    print(f"   python src/data_preparation.py\n")
    
    print(f"5. Train models:")
    print(f"   python src/model_training.py\n")
    
    print(f"6. Start application:")
    print(f"   Terminal 1: python src/api.py")
    print(f"   Terminal 2: streamlit run frontend/app.py\n")
    
    print(f"7. Run tests:")
    print(f"   pytest tests/test_suite.py -v\n")
    
    print("="*60)
    print("For full documentation, see:")
    print("  - README.md")
    print("  - docs/DOCUMENTATION.md")
    print("  - SUBMISSION_SUMMARY.md")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
    except Exception as e:
        print(f"\n\nError during setup: {e}")
