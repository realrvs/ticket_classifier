# train.py (исправленная версия)
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AdamW, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from models.bert_classifier import BERTTicketClassifier, TicketDataProcessor

# Настройки
MODEL_NAME = "bert-base-multilingual-cased"
NUM_LABELS = 6
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🚀 Используется устройство: {DEVICE}")

class TicketDataset(Dataset):
    def __init__(self, texts, labels, processor):
        self.texts = texts
        self.labels = labels
        self.processor = processor
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Токенизируем каждый текст отдельно
        encoding = self.processor.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',  # Важно: паддинг до максимальной длины
            max_length=self.processor.max_length,
            return_tensors='pt'
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

def collate_fn(batch):
    """Функция для корректной сборки батча"""
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }

def load_data(data_path: str):
    """Загрузка и подготовка данных"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    texts = [item['text'] for item in data]
    labels = [item['category'] for item in data]
    
    return texts, labels

def plot_training_history(history):
    """Визуализация обучения"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy
    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()

def plot_confusion_matrix(y_true, y_pred, categories):
    """Матрица ошибок"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=categories, yticklabels=categories)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()

def train():
    print("📚 Загрузка данных...")
    texts, labels = load_data("data/tickets.json")
    
    # Разделение на train/val/test
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )
    
    print(f"📊 Размеры: Train={len(train_texts)}, Val={len(val_texts)}, Test={len(test_texts)}")
    
    # Инициализация процессора
    processor = TicketDataProcessor(MODEL_NAME, MAX_LENGTH)
    
    # Создание датасетов
    train_dataset = TicketDataset(train_texts, train_labels, processor)
    val_dataset = TicketDataset(val_texts, val_labels, processor)
    test_dataset = TicketDataset(test_texts, test_labels, processor)
    
    # Важно: используем collate_fn
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # Загрузка модели
    print("🤖 Загрузка BERT модели...")
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.num_labels = NUM_LABELS
    model = BERTTicketClassifier.from_pretrained(MODEL_NAME, config=config)
    model.to(DEVICE)
    
    # Оптимизатор и scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, correct_bias=False)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )
    
    # Обучение
    print("🏋️ Начало обучения...")
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    categories = ["Тех. проблема", "Биллинг", "Новая функция", "Доступ", "API", "Жалоба"]
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0
        train_preds, train_true = [], []
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]')
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs['loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs['logits'], dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_true.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = accuracy_score(train_true, train_preds)
        
        # Validation
        model.eval()
        val_loss = 0
        val_preds, val_true = [], []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]'):
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs['loss'].item()
                preds = torch.argmax(outputs['logits'], dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_true, val_preds)
        
        # Сохраняем историю
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"\n📈 Epoch {epoch+1}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Сохраняем чекпоинт после каждой эпохи
        model.save_pretrained(f"saved_model_epoch_{epoch+1}")
        processor.tokenizer.save_pretrained(f"saved_model_epoch_{epoch+1}")
    
    # Сохранение финальной модели
    model.save_pretrained("saved_model")
    processor.tokenizer.save_pretrained("saved_model")
    print("✅ Модель сохранена в 'saved_model'")
    
    # Оценка на тестовой выборке
    print("\n🧪 Оценка на тестовой выборке...")
    model.eval()
    test_preds, test_true = [], []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Testing'):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs['logits'], dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_true.extend(labels.cpu().numpy())
    
    print("\n📋 Classification Report:")
    print(classification_report(test_true, test_preds, target_names=categories))
    
    # Визуализация
    plot_training_history(history)
    plot_confusion_matrix(test_true, test_preds, categories)
    
    # Сохраняем метрики
    metrics = {
        'test_accuracy': accuracy_score(test_true, test_preds),
        'num_samples': len(texts),
        'categories': categories,
        'history': history
    }
    
    with open('saved_model/metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print(f"\n🎉 Обучение завершено! Test Accuracy: {metrics['test_accuracy']:.4f}")

if __name__ == "__main__":
    train()