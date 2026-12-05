# syntax=docker/dockerfile:1

# ---- builder: needs network, produces the retrieval artifacts -------------------
FROM python:3.13-slim AS builder

WORKDIR /app
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY Task/ ./Task/
# The Hebrew terminology is committed: generating it needs a translation model, which
# this image deliberately does not carry. See scripts/build_artifacts.py.
COPY artifacts/ ./artifacts/

RUN pip install --no-cache-dir --no-deps -e . \
 && python scripts/build_artifacts.py \
 && rm -rf /app/data/raw

# ---- runtime: no network, no torch, no translation model -----------------------
FROM python:3.13-slim AS runtime

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY Task/ ./Task/
COPY --from=builder /app/artifacts/ ./artifacts/
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health').read()"

CMD ["uvicorn", "c2d.api:app", "--host", "0.0.0.0", "--port", "8000"]
