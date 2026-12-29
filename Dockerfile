FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements-serve.txt .

RUN pip install --no-cache-dir -r requirements-serve.txt

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Model download URL supplied as a Docker build argument
ARG MODEL_ZIP_URL=https://github.com/Shahistha08/Ticket-Router-EL-Shahistha-25P81A66Q7/releases/download/model-v1.0.0/ticketrouter-model-v1.1.zip
ENV MODEL_ZIP_URL=${MODEL_ZIP_URL}

RUN python -c "import io, os, urllib.request, zipfile, pathlib; data=urllib.request.urlopen(os.environ['MODEL_ZIP_URL'], timeout=180).read(); pathlib.Path('/app/models').mkdir(parents=True, exist_ok=True); z=zipfile.ZipFile(io.BytesIO(data)); z.extractall('/app/models'); required={'config.json','model.pt','featurizer.json'}; actual={p.name for p in pathlib.Path('/app/models').iterdir()}; missing=required-actual; assert not missing, 'Missing model files: '+str(missing); print('All model files downloaded successfully')"

COPY app/ ./app/
COPY src/ ./src/

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
