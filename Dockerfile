FROM python:3.11-slim

# Рабочая директория
WORKDIR /app

# Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Копируем requirements и устанавливаем зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем приложение
COPY . .

# Создаём директории для данных
RUN mkdir -p /app/chroma_db /app/uploaded_vault

# Порт приложения
EXPOSE 8087

# Команда запуска
CMD ["python", "main.py", "--port", "8087"]
