FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
# requirements.txt allows any ChromaDB 1.x. Pin the version already tested with this app.
RUN pip install --no-cache-dir -r requirements.txt "chromadb==1.5.9"

COPY app ./app
COPY scripts ./scripts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
