# Практическая №2, вариант 3: RAG + векторная БД

Сервис, который отвечает на вопросы сотрудников по содержимому внутренних регламентов (PDF, DOCX).
Отчёт: [отчет.md](отчет.md). Исходник схемы: [architecture.drawio](architecture.drawio).

![Архитектура](architecture.drawio.png)

## Запуск

Нужен Docker с не менее 8 ГБ памяти. В первый раз скачивается около 9 ГБ: образы 5,8 ГБ (ollama с библиотеками CUDA 5,1 ГБ), модели bge-m3 1,2 ГБ и qwen2.5:3b 1,9 ГБ.

```bash
docker compose up -d                                              # postgres+pgvector, ollama (+ загрузка моделей), rag-app (API :8000)
docker compose run --rm rag-app python -m rag.gen_corpus          # 36 регламентов в data/docs + факты для оценки
docker compose run --rm rag-app python -m rag.ingest              # parse -> chunk -> embed -> pgvector
docker compose run --rm rag-app python -m rag.evaluate            # метрики поиска и ответов -> results/
docker compose run --rm rag-app python -m rag.bench_hnsw          # HNSW против точного поиска на 50 000 векторов
```

Использовать RAG удобно через Swagger: http://localhost:8000/docs

```bash
docker exec rag-app python -c "import httpx; print(httpx.get('http://localhost:8000/ask', params={'q': 'Сколько суточных у логистов?'}, timeout=120).json())"
```

Корпус уже лежит в `data/docs`, поэтому шаг `gen_corpus` можно пропустить. Содержимое генератор создаёт одно и то же (seed фиксированный), но в PDF записывается дата создания поэтому `ingest` загрузит их заново, заменив старые чанки.
