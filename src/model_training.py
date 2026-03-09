"""
Model Training for Emotion Detection
"""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np
import json
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import ROBERTA_CONFIG, DISTILBERT_CONFIG, DATA_DIR, MODELS_DIR

class EmotionDataset(Dataset):
    """Dataset for emotion classification"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_data():
    """Load prepared data"""
    data_dir = DATA_DIR / "processed"
    
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    
    with open(data_dir / "label_mapping.json", 'r') as f:
        label_mapping = json.load(f)
    
    return train_df, val_df, test_df, label_mapping

def train_model(model_type='roberta'):
    """Train a model"""
    
    print(f"\n{'='*60}")
    print(f"Training {model_type} model")
    print(f"{'='*60}\n")
    
    # Get config
    config = ROBERTA_CONFIG if model_type == 'roberta' else DISTILBERT_CONFIG
    
    # Load data
    print("Loading data...")
    train_df, val_df, test_df, label_mapping = load_data()
    
    num_labels = len(label_mapping['label2id'])
    print(f"Number of emotions: {num_labels}")
    
    # Initialize tokenizer and model
    print(f"Loading {config['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    model = AutoModelForSequenceClassification.from_pretrained(
        config['model_name'],
        num_labels=num_labels
    )
    
    # Device with explicit GPU info
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        device = torch.device('cpu')
        print(f"⚠️  Using CPU (GPU not available)")

    model.to(device)
    
    # Create datasets
    train_dataset = EmotionDataset(
        train_df['text'].tolist(),
        train_df['label'].tolist(),
        tokenizer,
        config['max_length']
    )
    
    val_dataset = EmotionDataset(
        val_df['text'].tolist(),
        val_df['label'].tolist(),
        tokenizer,
        config['max_length']
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'])
    
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=config['learning_rate'])
    total_steps = len(train_loader) * config['epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Training loop
    best_val_acc = 0
    
    for epoch in range(config['epochs']):
        print(f"\nEpoch {epoch + 1}/{config['epochs']}")
        
        # Train
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []
        
        for batch in tqdm(train_loader, desc="Training"):
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            
            preds = torch.argmax(outputs.logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
        
        train_acc = accuracy_score(train_labels, train_preds)
        avg_train_loss = train_loss / len(train_loader)
        
        # Validate
        model.eval()
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_acc = accuracy_score(val_labels, val_preds)
        
        print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            output_dir = MODELS_DIR / model_type
            output_dir.mkdir(parents=True, exist_ok=True)
            
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            
            # Save label mapping
            with open(output_dir / "label_mapping.json", 'w') as f:
                json.dump(label_mapping, f, indent=2)
            
            print(f"Saved best model (val_acc: {val_acc:.4f})")
    
    print(f"\nTraining complete! Best val accuracy: {best_val_acc:.4f}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_dataset = EmotionDataset(
        test_df['text'].tolist(),
        test_df['label'].tolist(),
        tokenizer,
        config['max_length']
    )
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'])
    
    model.eval()
    test_preds = []
    test_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
    
    test_acc = accuracy_score(test_labels, test_preds)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    
    # Classification report
    id2label = label_mapping['id2label']
    target_names = [id2label[str(i)] for i in range(len(id2label))]
    
    report = classification_report(test_labels, test_preds, target_names=target_names)
    print("\nClassification Report:")
    print(report)
    
    # Save report
    output_dir = MODELS_DIR / model_type
    with open(output_dir / "evaluation_report.txt", 'w') as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    
    return model, tokenizer

if __name__ == "__main__":
    # Train RoBERTa
    print("Training RoBERTa model...")
    train_model('roberta')
    
    # Train DistilBERT
    print("\n" + "="*60)
    print("Training DistilBERT model...")
    train_model('distilbert')
    
    print("\nAll models trained successfully!")
