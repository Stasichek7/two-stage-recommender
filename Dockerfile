FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

USER app
ENV RECSYS_ARTIFACTS=/artifacts
EXPOSE 8000
CMD ["uvicorn", "recsys.api:app", "--host", "0.0.0.0", "--port", "8000"]
