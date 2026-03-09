"""
Auto-download trained models for evaluators
"""
import os
import zipfile
import time
from pathlib import Path
import requests
from tqdm import tqdm

# Replace these with YOUR Google Drive file IDs
ROBERTA_FILE_ID = "1oRUme4YI5pBIXkAPX4NVvYGLw9OrkSnG"
DISTILBERT_FILE_ID = "1KB4piDW2z2hpUW68SaLGPhdElw-CLW-g"
REQUEST_TIMEOUT_SECONDS = 60
MAX_DOWNLOAD_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2

def download_file_from_google_drive(file_id, destination):
    """Download file from Google Drive"""
    URL = "https://docs.google.com/uc?export=download"

    last_error = None
    for attempt in range(1, MAX_DOWNLOAD_RETRIES + 1):
        try:
            with requests.Session() as session:
                response = session.get(
                    URL,
                    params={"id": file_id},
                    stream=True,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                token = get_confirm_token(response)

                if token:
                    params = {"id": file_id, "confirm": token}
                    response = session.get(
                        URL,
                        params=params,
                        stream=True,
                        timeout=REQUEST_TIMEOUT_SECONDS,
                    )
                    response.raise_for_status()

                save_response_content(response, destination)
                return
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_DOWNLOAD_RETRIES:
                wait_seconds = RETRY_BACKOFF_SECONDS * attempt
                print(f"Download failed (attempt {attempt}/{MAX_DOWNLOAD_RETRIES}). Retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)
            else:
                raise RuntimeError(f"Failed to download file after {MAX_DOWNLOAD_RETRIES} attempts") from last_error

def get_confirm_token(response):
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            return value
    return None

def save_response_content(response, destination):
    CHUNK_SIZE = 32768

    total_bytes = 0
    with open(destination, "wb") as f:
        for chunk in tqdm(response.iter_content(CHUNK_SIZE)):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

    if total_bytes == 0:
        raise RuntimeError(f"Downloaded file is empty: {destination}")

def extract_zip(zip_path, extract_to):
    """Extract zip file"""
    print(f"Extracting {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Invalid zip file downloaded: {zip_path}") from exc
    print("✓ Extracted!")

def main():
    """Download and extract models"""
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("  DOWNLOADING TRAINED MODELS")
    print("="*60)
    
    # Download RoBERTa
    if not (models_dir / "roberta" / "config.json").exists():
        print("\n📥 Downloading RoBERTa model...")
        download_file_from_google_drive(ROBERTA_FILE_ID, "roberta_model.zip")
        extract_zip("roberta_model.zip", "models")
        os.remove("roberta_model.zip")
    else:
        print("✓ RoBERTa model already exists")
    
    # Download DistilBERT
    if not (models_dir / "distilbert" / "config.json").exists():
        print("\n📥 Downloading DistilBERT model...")
        download_file_from_google_drive(DISTILBERT_FILE_ID, "distilbert_model.zip")
        extract_zip("distilbert_model.zip", "models")
        os.remove("distilbert_model.zip")
    else:
        print("✓ DistilBERT model already exists")
    
    print("\n" + "="*60)
    print("  ✅ ALL MODELS DOWNLOADED!")
    print("="*60)
    print("\nYou can now run:")
    print("  python src/api.py")
    print("  streamlit run frontend/app.py")

if __name__ == "__main__":
    main()