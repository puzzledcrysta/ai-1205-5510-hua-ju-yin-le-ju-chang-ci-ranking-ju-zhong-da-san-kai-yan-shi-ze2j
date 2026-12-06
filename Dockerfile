FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    THEATER_RANK_DB=/app/data/stage_rank.db \
    THEATER_RANK_SNAPSHOT=/app/data/stage_policy_snapshot.json

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "theater_stage_rank.server", "--host", "0.0.0.0", "--port", "8000"]
