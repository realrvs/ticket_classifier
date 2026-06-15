# data/generate_data.py
import json
import random
import pandas as pd
from typing import List, Dict, Tuple

# Категории тикетов
CATEGORIES = {
    0: "Техническая проблема / Баг",
    1: "Вопрос по биллингу / Оплате",
    2: "Запрос на новую функцию",
    3: "Проблема с доступом / Аккаунтом",
    4: "Вопрос по документации / API",
    5: "Жалоба на качество обслуживания"
}

# Шаблоны для каждой категории
TEMPLATES = {
    0: [
        "Приложение вылетает при открытии {feature}",
        "Ошибка {error_code} при загрузке страницы",
        "Не работает кнопка {button_name}",
        "Функция {feature} не отвечает",
        "Получаю ошибку сервера 500 при выполнении {action}"
    ],
    1: [
        "Списана двойная оплата за {plan}",
        "Не пришла квитанция об оплате {invoice_id}",
        "Как изменить способ оплаты?",
        "Хочу отменить подписку на {plan}",
        "Неправильная сумма в счете"
    ],
    2: [
        "Было бы здорово добавить {feature}",
        "Хотелось бы интеграцию с {service}",
        "Можно ли реализовать {functionality}?",
        "Когда появится функция {feature}?",
        "Добавьте, пожалуйста, экспорт в {format}"
    ],
    3: [
        "Не могу войти в аккаунт",
        "Забыл пароль от {product}",
        "Двухфакторная аутентификация не приходит",
        "Аккаунт заблокирован без причины",
        "Не приходит письмо для подтверждения"
    ],
    4: [
        "Как использовать {endpoint} в API?",
        "Непонятна документация по {topic}",
        "Почему {method} возвращает ошибку?",
        "Пример кода для {language} не работает",
        "Какие лимиты у API?"
    ],
    5: [
        "Очень медленная работа поддержки",
        "Сотрудник {name} был невежлив",
        "Проблема не решена за {days} дней",
        "Разочарован качеством сервиса",
        "Не получил ответ на свой вопрос"
    ]
}

# Словари для заполнения шаблонов
FEATURES = ["профиля", "поиска", "фильтрации", "отчетов", "дашборда"]
ERROR_CODES = ["404", "403", "500", "502", "Timeout"]
BUTTONS = ["Сохранить", "Отправить", "Удалить", "Редактировать"]
ACTIONS = ["запроса к API", "загрузки файла", "сохранения настроек", "экспорта данных"]
PLANS = ["Базовый", "Премиум", "Бизнес", "Корпоративный"]
SERVICES = ["Slack", "Telegram", "Discord", "Jira", "GitHub"]
FORMATS = ["CSV", "Excel", "JSON", "PDF"]
ENDPOINTS = ["/users", "/orders", "/payments", "/auth"]
LANGUAGES = ["Python", "JavaScript", "Java", "Go"]
NAMES = ["Анна", "Иван", "Мария", "Алексей", "Екатерина"]

def generate_ticket(category: int) -> str:
    """Генерирует текст тикета на основе категории"""
    template = random.choice(TEMPLATES[category])
    
    # Заполняем шаблоны
    replacements = {
        "{feature}": random.choice(FEATURES),
        "{error_code}": random.choice(ERROR_CODES),
        "{button_name}": random.choice(BUTTONS),
        "{action}": random.choice(ACTIONS),
        "{plan}": random.choice(PLANS),
        "{invoice_id}": f"INV-{random.randint(1000, 9999)}",
        "{service}": random.choice(SERVICES),
        "{functionality}": random.choice(FEATURES + ["автоматическую отправку", "кастомные уведомления"]),
        "{format}": random.choice(FORMATS),
        "{product}": random.choice(["Профи", "Базовый", "Премиум"]),
        "{endpoint}": random.choice(ENDPOINTS),
        "{topic}": random.choice(["авторизация", "пагинация", "фильтры", "webhook"]),
        "{method}": random.choice(["GET", "POST", "PUT", "DELETE"]),
        "{language}": random.choice(LANGUAGES),
        "{name}": random.choice(NAMES),
        "{days}": str(random.randint(3, 14))
    }
    
    for placeholder, value in replacements.items():
        template = template.replace(placeholder, value)
    
    return template

def generate_dataset(num_samples: int = 10000) -> pd.DataFrame:
    """Генерирует датасет тикетов"""
    tickets = []
    categories = list(CATEGORIES.keys())
    # Неравномерное распределение для реализма
    weights = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
    
    for _ in range(num_samples):
        category = random.choices(categories, weights=weights)[0]
        # Добавляем немного шума
        noise_variations = [
            lambda t: t,
            lambda t: t.lower(),
            lambda t: f"Здравствуйте! {t}",
            lambda t: f"Проблема: {t}",
            lambda t: f"{t} Срочно!"
        ]
        text = random.choice(noise_variations)(generate_ticket(category))
        
        tickets.append({
            "text": text,
            "category": category,
            "category_name": CATEGORIES[category]
        })
    
    return pd.DataFrame(tickets)

if __name__ == "__main__":
    df = generate_dataset(10000)
    df.to_json("tickets.json", orient="records", force_ascii=False, indent=2)
    print(f"✅ Сгенерировано {len(df)} тикетов")
    print("\nРаспределение по категориям:")
    print(df['category_name'].value_counts())