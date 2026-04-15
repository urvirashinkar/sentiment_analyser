import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import os

class SentimentDataset(Dataset):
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

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train():
    print("Loading data...")
    # Load dataset
    df = pd.read_csv('hinglish_sentiment_l3cube_autolabeled.csv')
    
    # Drop rows with missing values
    df = df.dropna(subset=['text', 'auto_label'])
    
    # Map labels to integers
    label_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['label_id'] = df['auto_label'].map(label_mapping)
    
    # Remove any unmapped labels
    df = df.dropna(subset=['label_id'])
    df['label_id'] = df['label_id'].astype(int)
    
    print(f"Dataset size: {len(df)}")
    
    texts = df['text'].tolist()
    labels = df['label_id'].tolist()
    
    # Split the dataset
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.1, random_state=42
    )
    
    print("Loading tokenizer...")
    model_name = 'xlm-roberta-base'
    tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)
    
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)
    
    print("Loading model...")
    # 3 classes: negative (0), neutral (1), positive (2)
    model = XLMRobertaForSequenceClassification.from_pretrained(model_name, num_labels=3)
    
    # Define training arguments
    output_dir = './results'
    model_dir = './sentiment_model'
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,              # Increased to 5 for better accuracy
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    print("Starting training...")
    trainer.train()
    
    print(f"Saving model to {model_dir}...")
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print("Training complete! Model saved.")

if __name__ == "__main__":
    train()
