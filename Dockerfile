FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY darra/ darra/
COPY web/ web/
COPY artifacts/ artifacts/
ENV PORT=7860
# the accounts database (SQLite). /tmp is always writable on Hugging Face; the free disk is wiped on restart.
ENV DARRA_DB=/tmp/darra.db
EXPOSE 7860
CMD ["sh", "-c", "uvicorn darra.api:app --host 0.0.0.0 --port ${PORT}"]
