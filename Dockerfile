FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=3 HF_HOME=/opt/hf
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU-only torch (much smaller than the default CUDA build)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY versions.txt requirements.txt ./
RUN pip install -r versions.txt -r requirements.txt
# download the CLIP checker once at build time, so the server starts without internet
RUN python -c "from transformers import CLIPModel, CLIPProcessor as P; n='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(n); P.from_pretrained(n)"
ENV HF_HUB_OFFLINE=1
COPY . .
CMD exec gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 300 app:app
