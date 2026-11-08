# Build the GUI, then serve it from the Python backend in a single image.

FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
COPY config/ config/
# The CPU build of PyTorch, for the trained retriever. The default build carries CUDA
# libraries the container never uses.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e '.[api,rag,embed]'
COPY --from=frontend /frontend/dist frontend/dist

RUN useradd --create-home --uid 1000 app && mkdir -p data artifacts && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["unnamed", "serve", "--host", "0.0.0.0", "--port", "8000"]
