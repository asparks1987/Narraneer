FROM python:3.12.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
WORKDIR /app
COPY deploy/space/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt gradio==5.49.1
COPY --chown=app:app deploy/space/audio8_worker.py deploy/space/audio8_worker.py
COPY --chown=app:app deploy/public/app.py deploy/public/index.html deploy/public/
COPY LICENSE /app/LICENSE
USER app
ENV GRADIO_ANALYTICS_ENABLED=False HF_HUB_DISABLE_IMPLICIT_TOKEN=1
EXPOSE 7860
CMD ["uvicorn", "deploy.public.app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log", "--ws", "none", "--workers", "1", "--limit-concurrency", "16"]
