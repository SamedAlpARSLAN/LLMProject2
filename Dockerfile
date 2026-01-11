FROM python:3.12-slim

WORKDIR /app

# Sistem bağımlılıkları
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates git \
    libjpeg62-turbo libfreetype6 zlib1g \
 && rm -rf /var/lib/apt/lists/*

# 1) Paket yöneticisi
RUN python -m pip install --no-cache-dir --upgrade pip

# 2) NumPy 1.x (NumPy 2 çakışmasını önlemek için)
RUN pip install --no-cache-dir "numpy<2"

# 3) PyTorch (CPU)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.2.2

# 4) Proje bağımlılıkları (PyPDF2, tqdm, reportlab vs. buradan gelir)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 5) Proje dosyaları
COPY . /app
ENV PYTHONUNBUFFERED=1

# Varsayılan komut (docker_run.ps1 zaten override ediyor)
CMD ["python", "SINEGRAF_CAUSAL_LM/scripts/run_inference.py"]
