import requests
import json
import time
import os
from datetime import datetime
import pytz
from tzlocal import get_localzone

# ====================================================================
# 1. КОНФИГУРАЦИЯ И КОНСТАНТЫ
# ====================================================================

# --- Ollama API & Модель ---
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:1b"
HISTORY_FILE = "chat_history.json"

# --- Управление Контекстом (Памятью) ---
MAX_MESSAGES_COUNT = 20 
# Максимальное число сообщений перед запуском сжатия (компрессии).
COMPRESSION_PROMPT = """
Ты — Менеджер Памяти. Твоя задача — сжать всю предоставленную ниже историю диалога между пользователем (user) и ассистентом (assistant) в ОДИН АБЗАЦ. Этот абзац станет единственным "контекстом" для будущих запросов.

Твоё резюме должно быть максимально кратким и содержать ТОЛЬКО ФАКТЫ, которые модель должна помнить:
1. Ключевые личные данные или предпочтения пользователя (имя, хобби, недавние планы).
2. Задачи, которые были поставлены, но еще не завершены.
3. Важная информация, которую нужно воспроизвести точно (например, договорённости, адреса, специфические данные).

УДАЛИ все приветствия, прощания, пустые фразы и рассуждения. Начни абзац сразу с сути.
"""

# --- НОВЫЙ СИСТЕМНЫЙ ПРОМПТ ---
DEFAULT_SYSTEM_PROMPT = """
Сюда вписиваю промт для личности нейросети
"""
# --------------------------------------------------------------------

# --- Параметры Автоматической Архивации ---
MINUTES_INTERVAL = 5 
ARCHIVE_DIR = "history_archives"
last_periodic_save_time = time.time()


# ====================================================================
# 2. ФУНКЦИИ УПРАВЛЕНИЯ ФАЙЛАМИ
# ====================================================================

def load_history() -> list:
    """Загружает историю чата из JSON-файла или инициализирует новую."""
    default_history = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history = json.load(f)
                
                if isinstance(history, list) and history:
                    print(f"✅ История загружена из {HISTORY_FILE}. Длина: {len(history)} сообщений.")
                    return history
                else:
                    print(f"⚠️ Файл {HISTORY_FILE} пуст или некорректен.")
        except (json.JSONDecodeError, Exception) as e:
            print(f"⚠️ Ошибка чтения файла ({e}).")
            
    print("🆕 Начата новая сессия.")
    return default_history

def save_history(history: list):
    """Сохраняет текущую историю чата в основной JSON-файл."""
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=4)
        print(f"💾 Автоматическое сохранение: история сохранена в {HISTORY_FILE}.")
    except Exception as e:
        print(f"❌ Не удалось сохранить историю: {e}")

def reset_history():
    """Удаляет файл истории и пересоздает его с системным промптом."""
    global chat_history
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    chat_history = load_history()
    print("\n\n🔥 ИСТОРИЯ СБРОШЕНА: Начата новая сессия.")
    print("==================================================")


def periodic_save_history(history: list):
    """Периодически создает архивную папку с историей."""
    global last_periodic_save_time
    
    current_time = time.time()
    if (current_time - last_periodic_save_time) >= (MINUTES_INTERVAL * 60):
        timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        new_archive_path = os.path.join(ARCHIVE_DIR, timestamp_str)
        
        try:
            os.makedirs(new_archive_path, exist_ok=True)
            archive_file_path = os.path.join(new_archive_path, "chat_history.json")
            with open(archive_file_path, 'w', encoding='utf-8') as f:
                json.dump(history, f, ensure_ascii=False, indent=4)
                
            print(f"\n📂 АРХИВАЦИЯ: История заархивирована в {new_archive_path}")
            last_periodic_save_time = current_time
            
        except Exception as e:
            print(f"\n❌ Ошибка при создании архива: {e}")


# ====================================================================
# 3. ФУНКЦИИ ВЗАИМОДЕЙСТВИЯ С OLLAMA
# ====================================================================

def get_current_datetime_string():
    """Возвращает форматированную строку с текущей датой и временем ОС."""
    try:
        local_tz = get_localzone() 
        now = datetime.now(local_tz)
        timezone_name = now.tzname() 
    except Exception:
        now = datetime.now(pytz.utc)
        timezone_name = 'UTC'

    return now.strftime(f"%A, %d %B %Y г., %H:%M:%S ({timezone_name})")

def stream_ollama_response(messages: list) -> str:
    """
    ОБНОВЛЕНО: Отправляет запрос к API Ollama, получает ответ в потоковом режиме 
    (стриминг) и выводит его в консоль по частям, возвращая полный текст.
    """
    
    # 1. Конвертируем список сообщений в единую строку 'prompt'
    prompt_parts = [f"{msg['role']}: {msg['content']}" for msg in messages]
    full_prompt = "\n".join(prompt_parts) + "\nassistant: " 

    # 2. Формируем Payload для /api/generate
    payload = {
        "model": MODEL_NAME,
        "prompt": full_prompt,
        "stream": True,  # <-- Включен стриминг
        "options": {
            "temperature": 0.7, 
            "num_predict": 512, 
        }
    }
    
    full_reply_text = ""
    print(f"🤖 Assistant: ", end="", flush=True) # Начинаем вывод

    try:
        # Таймаут увеличен до 5 минут (300 секунд) для устойчивости
        with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as response:
            response.raise_for_status()
            
            # Читаем ответ по строкам
            for line in response.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line)
                        content = chunk.get('response', '')
                        
                        # Выводим часть ответа сразу в консоль
                        print(content, end="", flush=True) 
                        full_reply_text += content
                        
                        # Условие завершения стриминга
                        if chunk.get('done'):
                            break
                    except json.JSONDecodeError:
                        continue
        
        print("\n") # Переход на новую строку после завершения ответа
        return full_reply_text
        
    except requests.exceptions.RequestException as e:
        print("\n") # Переход на новую строку, если произошла ошибка
        return f"ОШИБКА ПОДКЛЮЧЕНИЯ: Не удалось подключиться к Ollama. Детали: {e}"

def compress_history(history_to_compress: list) -> list:
    """
    Вызывает Ollama для сжатия старой истории в один системный промпт.
    """
    
    print("\n⏳ **ТРЕБУЕТСЯ СЖАТИЕ ПАМЯТИ**...")
    
    # Мы берем все, кроме первого (системного) сообщения, для сжатия
    messages_to_sum = history_to_compress[1:] 

    # Создаем историю для запроса сжатия:
    compression_messages = [
        {"role": "system", "content": COMPRESSION_PROMPT},
        *messages_to_sum
    ]
    
    # Конвертируем в строку 'prompt'
    prompt_parts = [f"{msg['role']}: {msg['content']}" for msg in compression_messages]
    full_prompt = "\n".join(prompt_parts) + "\nassistant: "

    payload = {
        "model": MODEL_NAME,
        "prompt": full_prompt, 
        "stream": True, 
        "options": {"temperature": 0.3} 
    }

    try:
        # Таймаут увеличен до 5 минут (300 секунд) для сложной задачи сжатия
        response = requests.post(OLLAMA_URL, json=payload, timeout=300) 
        response.raise_for_status()
        summary_text = response.json().get('response', "Не удалось сжать старый контекст.")
        
        # 3. Создаем новый, сжатый контекст
        # В новый системный промпт вставляем личность Элис и сжатый контекст
        new_system_message = {
            "role": "system",
            "content": f"{DEFAULT_SYSTEM_PROMPT}\n\n***Сжатая Память (Контекст) из прошлых {len(messages_to_sum)} сообщений:*** {summary_text}"
        }
        
        print("✅ СЖАТИЕ УСПЕШНО: Длина истории теперь 1 сообщение (контекст).")
        return [new_system_message]
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Ошибка при сжатии памяти. Сохраняем полную историю, чтобы не потерять данные: {e}")
        return history_to_compress


# ====================================================================
# 4. ОСНОВНАЯ ЛОГИКА ДИАЛОГА
# ====================================================================

# Инициализация глобальной памяти
chat_history = load_history() 

def chat_with_memory(user_input: str):
    global chat_history
    
    # 1. ПРОВЕРКА КОМАНДЫ СБРОСА
    if user_input.lower() == '!reset':
        reset_history()
        return "✅ Система сброшена."

    # 2. ПРОВЕРКА И СЖАТИЕ ПАМЯТИ
    if len(chat_history) > MAX_MESSAGES_COUNT:
        chat_history = compress_history(chat_history) 
        
    # 3. Добавляем новое сообщение пользователя в постоянную историю
    chat_history.append({"role": "user", "content": user_input})
    
    # 4. Создаем временную историю для отправки в Ollama
    temp_messages = chat_history[:] 
    
    # 5. Инжектируем текущую дату/время (ВРЕМЕННЫЙ КОНТЕКСТ)
    datetime_str = get_current_datetime_string()
    context_message = {
        "role": "system",
        "content": f"Внимание! Текущая дата и время, взятые из операционной системы, о которых ты должна знать: {datetime_str}. Используй эту информацию, если это релевантно запросу."
    }
    # Вставляем временный контекст сразу после первого системного промпта (индекс 1)
    temp_messages.insert(1, context_message)
    
    # 6. Получаем ответ, используя временную историю (стриминг)
    assistant_response = stream_ollama_response(temp_messages)
    
    # 7. Добавляем ответ модели в постоянную историю и сохраняем
    if not assistant_response.startswith("ОШИБКА ПОДКЛЮЧЕНИЯ") and assistant_response.strip():
        chat_history.append({"role": "assistant", "content": assistant_response})
        save_history(chat_history)
    
    return assistant_response

# ====================================================================
# 5. ИНТЕРАКТИВНЫЙ ЦИКЛ
# ====================================================================

def interactive_chat():
    global chat_history
    print("=" * 50)
    print(f"🤖 Начало интерактивного диалога с моделью: **{MODEL_NAME}**")
    print(f"🔌 Подключение к: {OLLAMA_URL}")
    print(f"⏳ Интервал архивации: {MINUTES_INTERVAL} минут. Лимит контекста: {MAX_MESSAGES_COUNT} сообщений.")
    print("💬 Введите 'выход', 'quit' или '!reset' для сброса истории.")
    print("=" * 50)
    
    try:
        while True:
            periodic_save_history(chat_history) 
            
            user_input = input("👤 Вы: ")
            
            if user_input.lower() in ['выход', 'quit', 'exit']:
                break
            
            if not user_input.strip():
                continue

            # Ответ выводится внутри chat_with_memory (через stream_ollama_response)
            chat_with_memory(user_input)
            
    except KeyboardInterrupt:
        print("\n\n🚨 Прерывание пользователем (Ctrl+C).")
    except Exception as e:
        print(f"\n❌ Произошла неожиданная ошибка: {e}")
    finally:
        print("\n⏳ Финализация...")
        save_history(chat_history)
        print("✅ Диалог завершен. До скорого.")

if __name__ == "__main__":
    interactive_chat()