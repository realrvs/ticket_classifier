# inference.py
import torch
from transformers import BertTokenizer
from models.bert_classifier import BERTTicketClassifier
import json

class TicketClassifier:
    """Класс для классификации тикетов"""
    
    def __init__(self, model_path: str = "saved_model"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model = BERTTicketClassifier.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Категории
        self.categories = {
            0: "Техническая проблема / Баг",
            1: "Вопрос по биллингу / Оплате",
            2: "Запрос на новую функцию",
            3: "Проблема с доступом / Аккаунтом",
            4: "Вопрос по документации / API",
            5: "Жалоба на качество обслуживания"
        }
    
    def predict(self, text: str, return_probs: bool = True) -> dict:
        """Предсказание категории тикета"""
        # Токенизация
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs['logits']
            probs = torch.softmax(logits, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        result = {
            "category_id": pred_class,
            "category_name": self.categories[pred_class],
            "confidence": probs[0][pred_class].item()
        }
        
        if return_probs:
            result["probabilities"] = {
                self.categories[i]: probs[0][i].item() 
                for i in range(len(self.categories))
            }
        
        return result
    
    def predict_batch(self, texts: list) -> list:
        """Batch предсказание"""
        return [self.predict(text, return_probs=False) for text in texts]

def main():
    # Загрузка модели
    classifier = TicketClassifier()
    
    # Примеры тикетов
    test_tickets = [
        "Приложение вылетает при открытии профиля, каждый раз падает",
        "Списано 5000 рублей дважды за подписку, верните деньги",
        "Добавьте пожалуйста интеграцию с Telegram, это было бы круто",
        "Не могу войти в аккаунт, пишет неверный пароль, хотя я его поменял",
        "Как получить API ключ для доступа к эндпоинту /users?",
        "Поддержка отвечает раз в 3 дня, это недопустимо для платной подписки"
    ]
    
    print("🎫 Классификация тикетов поддержки\n")
    print("="*60)
    
    for i, ticket in enumerate(test_tickets, 1):
        result = classifier.predict(ticket)
        print(f"\n📌 Тикет {i}:")
        print(f"  Текст: {ticket}")
        print(f"  Категория: {result['category_name']}")
        print(f"  Уверенность: {result['confidence']:.2%}")
        
        if result['confidence'] < 0.7:
            print("  ⚠️ Низкая уверенность, требуется ручная проверка")
        
        print("-"*60)
    
    # Пример с детальными вероятностями
    print("\n📊 Детальные вероятности для первого тикета:")
    result = classifier.predict(test_tickets[0])
    for cat, prob in result['probabilities'].items():
        bar = "█" * int(prob * 50)
        print(f"  {cat[:30]:<30}: {bar} {prob:.2%}")

if __name__ == "__main__":
    main()