"""
Enhanced Data Preparation for Emotion Detection
"""
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import EMOTIONS, DATA_DIR

def create_rich_sample_data():
    """Create diverse, contextually rich sample data"""
    print("Creating enhanced sample data...")
    
    samples = []
    
    # Much more diverse and contextually accurate examples
    emotion_examples = {
        'joy': [
            "Today is my birthday and I'm so excited!", 
            "I got the promotion I've been working towards!",
            "This is the happiest day of my life!",
            "I'm thrilled about starting this new chapter!",
            "What wonderful news! I can't stop smiling!",
            "I'm overjoyed with how everything turned out!",
            "This makes me so happy I could dance!",
            "Best day ever! Everything is going perfectly!",
        ] * 30,
        
        'sadness': [
            "I'm feeling really down today.",
            "This breakup has left me heartbroken.",
            "I miss them so much it hurts.",
            "Everything feels empty and meaningless.",
            "I can't stop crying about what happened.",
            "I feel so alone and isolated.",
            "The loss of my pet has devastated me.",
            "I'm depressed and can't find motivation.",
        ] * 30,
        
        'anger': [
            "I'm furious about how I was treated!",
            "This injustice makes my blood boil!",
            "I can't believe they would do something so disrespectful!",
            "I'm absolutely livid right now!",
            "How dare they! This is unacceptable!",
            "I'm so angry I could scream!",
            "This is outrageous and completely unfair!",
            "I'm fed up with being taken advantage of!",
        ] * 30,
        
        'fear': [
            "I'm terrified of what might happen next.",
            "This situation scares me so much.",
            "I'm afraid I won't be able to handle this.",
            "The uncertainty is making me anxious.",
            "I'm worried sick about the outcome.",
            "I have a bad feeling about this.",
            "What if everything goes wrong?",
            "I'm panicking about the future.",
        ] * 30,
        
        'love': [
            "I love you more than words can express!",
            "You mean everything to me.",
            "I cherish every moment we spend together.",
            "My heart is full of love for you.",
            "I adore everything about you!",
            "You're the love of my life.",
            "I'm so grateful to have you in my life.",
            "Being with you makes me complete.",
        ] * 30,
        
        'surprise': [
            "Wow! I didn't see that coming!",
            "This is so unexpected!",
            "I'm completely shocked by this news!",
            "What a pleasant surprise!",
            "I can't believe this is happening!",
            "This caught me completely off guard!",
            "How amazing and unexpected!",
            "I never thought this would happen!",
        ] * 30,
        
        'neutral': [
            "I went to the store today.",
            "The meeting is scheduled for tomorrow.",
            "It's a regular day at work.",
            "I had lunch at noon.",
            "The weather is normal for this time of year.",
            "I'm reviewing the documents.",
            "This is a standard procedure.",
            "I'll be there at the usual time.",
        ] * 30,
        
        'disgust': [
            "That's absolutely revolting!",
            "This makes me sick to my stomach.",
            "How disgusting and repulsive!",
            "I find this utterly repugnant.",
            "That's vile and nauseating.",
            "This is gross and unacceptable.",
            "I'm repelled by this behavior.",
            "That's so nasty I can't even look.",
        ] * 30,
        
        'excitement': [
            "I'm really excited about this new opportunity!",
            "I can't wait for the concert tomorrow!",
            "This is going to be amazing!",
            "I'm pumped and ready to go!",
            "I'm so hyped about the upcoming trip!",
            "This is going to be incredible!",
            "I'm thrilled about what's coming!",
            "I'm buzzing with excitement!",
        ] * 30,
        
        'disappointment': [
            "I expected so much more from this.",
            "This is really disappointing.",
            "I'm let down by the results.",
            "This didn't meet my expectations at all.",
            "I'm disappointed in how this turned out.",
            "This falls short of what I hoped for.",
            "I'm underwhelmed and disappointed.",
            "This is not what I was promised.",
        ] * 30,
        
        'hope': [
            "I hope everything works out for the best.",
            "I'm hopeful about the future.",
            "I believe things will get better.",
            "I'm optimistic about this opportunity.",
            "I hope my dreams come true.",
            "There's still hope for a positive outcome.",
            "I'm hoping for good news soon.",
            "I have faith that this will work out.",
        ] * 30,
        
        'anxiety': [
            "I'm so anxious about the exam tomorrow.",
            "I can't stop worrying about this.",
            "My anxiety is through the roof.",
            "I'm stressed and can't relax.",
            "I'm nervous and on edge.",
            "The pressure is making me anxious.",
            "I'm overwhelmed with worry.",
            "I can't shake this anxious feeling.",
        ] * 30,
        
        'relief': [
            "I'm so relieved it's finally over!",
            "What a relief to hear good news!",
            "Thank goodness everything worked out!",
            "I'm relieved that passed without incident.",
            "It's such a weight off my shoulders!",
            "I can finally breathe easy now.",
            "I'm relieved the worst is behind us.",
            "What a relief to know you're safe!",
        ] * 30,
        
        'gratitude': [
            "I'm so grateful for your help!",
            "Thank you so much for everything!",
            "I appreciate all that you've done.",
            "I'm thankful for this opportunity.",
            "I'm grateful to have you in my life.",
            "Thank you from the bottom of my heart.",
            "I'm so appreciative of your support.",
            "I'm blessed to have this.",
        ] * 30,
        
        'pride': [
            "I'm so proud of what I've accomplished!",
            "I'm proud of you for trying your best!",
            "This achievement fills me with pride.",
            "I'm proud to be part of this team.",
            "I take pride in my work.",
            "I'm proud of how far I've come.",
            "This is something to be proud of!",
            "I'm proud of my accomplishments.",
        ] * 30,
        
        'confusion': [
            "I don't understand what's happening.",
            "This is so confusing to me.",
            "I'm puzzled by this situation.",
            "I'm confused about what to do.",
            "This doesn't make any sense.",
            "I'm baffled by these results.",
            "I'm not sure I understand.",
            "This is perplexing and unclear.",
        ] * 30,
        
        'frustration': [
            "This is so frustrating!",
            "I'm frustrated with how slow this is.",
            "I'm exasperated by these problems.",
            "This constant issue is frustrating.",
            "I'm frustrated that nothing is working.",
            "This is irritating and annoying!",
            "I'm frustrated with the lack of progress.",
            "Why does this keep happening? So frustrating!",
        ] * 30,
        
        'boredom': [
            "I'm so bored right now.",
            "This is incredibly dull and boring.",
            "I have nothing interesting to do.",
            "This is putting me to sleep.",
            "I'm bored out of my mind.",
            "This is tedious and monotonous.",
            "I'm bored with this repetitive task.",
            "Nothing exciting is happening.",
        ] * 30,
        
        'interest': [
            "This is really interesting!",
            "I'm curious to learn more about this.",
            "This topic fascinates me.",
            "I find this very intriguing.",
            "This has captured my attention.",
            "I'm interested in exploring this further.",
            "This is engaging and thought-provoking.",
            "I'm keen to know more!",
        ] * 30,
        
        'shame': [
            "I'm ashamed of what I did.",
            "I feel so embarrassed and ashamed.",
            "I'm humiliated by my actions.",
            "I'm ashamed to show my face.",
            "I feel guilty and ashamed.",
            "This is shameful and embarrassing.",
            "I'm mortified by this situation.",
            "I feel ashamed of myself.",
        ] * 30,
    }
    
    for emotion, texts in emotion_examples.items():
        for text in texts:
            samples.append({'text': text, 'emotion': emotion})
    
    return pd.DataFrame(samples)

def load_emotion_data():
    """Load emotion dataset"""
    print("Loading emotion dataset...")
    
    try:
        dataset = load_dataset('emotion')
        
        train_data = dataset['train'].to_pandas()
        val_data = dataset['validation'].to_pandas()
        test_data = dataset['test'].to_pandas()
        
        df = pd.concat([train_data, val_data, test_data], ignore_index=True)
        df = df.rename(columns={'text': 'text', 'label': 'emotion_id'})
        
        emotion_map = {0: 'sadness', 1: 'joy', 2: 'love', 3: 'anger', 4: 'fear', 5: 'surprise'}
        df['emotion'] = df['emotion_id'].map(emotion_map)
        
        print(f"Loaded {len(df)} samples from HuggingFace")
        return df
        
    except Exception as e:
        print(f"Couldn't load HuggingFace dataset: {e}")
        return pd.DataFrame()

def preprocess_text(text):
    """Clean text"""
    if not isinstance(text, str):
        return ""
    
    text = text.lower().strip()
    text = ' '.join(text.split())
    
    return text

def prepare_and_save_data():
    """Main data preparation pipeline"""
    
    # Load HuggingFace data
    hf_df = load_emotion_data()
    
    # Create rich sample data
    sample_df = create_rich_sample_data()
    
    # Combine
    if len(hf_df) > 0:
        df = pd.concat([hf_df, sample_df], ignore_index=True)
    else:
        df = sample_df
    
    print(f"\nTotal samples: {len(df)}")
    
    # Preprocess
    print("Preprocessing text...")
    df['text'] = df['text'].apply(preprocess_text)
    df = df[df['text'].str.len() > 0]
    df = df[df['emotion'].isin(EMOTIONS)]
    
    print(f"\nEmotion distribution:")
    print(df['emotion'].value_counts())
    
    # Create label mapping
    unique_emotions = sorted(df['emotion'].unique())
    label2id = {label: idx for idx, label in enumerate(unique_emotions)}
    id2label = {idx: label for label, idx in label2id.items()}
    
    df['label'] = df['emotion'].map(label2id)
    
    # Split data
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['label'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['label'])
    
    # Save
    output_dir = DATA_DIR / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    
    with open(output_dir / "label_mapping.json", 'w') as f:
        json.dump({'label2id': label2id, 'id2label': id2label}, f, indent=2)
    
    print(f"\nData saved to {output_dir}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Unique emotions: {len(unique_emotions)}")
    
    return train_df, val_df, test_df, label2id, id2label

if __name__ == "__main__":
    prepare_and_save_data()
    print("\nData preparation complete!")