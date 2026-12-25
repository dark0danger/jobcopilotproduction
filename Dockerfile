FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md main.py report.py ./
COPY agents/ ./agents/
COPY core/ ./core/
COPY infra/ ./infra/
COPY data/ ./data/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

ENTRYPOINT ["python", "main.py"]
CMD ["--input", "case0"]
