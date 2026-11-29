FROM python:3.13-slim

# без шрифта reportlab рисует кириллицу квадратами
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag ./rag

ENV PYTHONUNBUFFERED=1
