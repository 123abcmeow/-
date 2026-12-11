FROM python:3.11-slim

# 安裝 OpenCV / 影像處理常見的系統底層套件（視影像組套件需求而定）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先複製各資料夾的 requirements.txt 以利用 Docker 快取加速建置
COPY image_recognition/requirements.txt ./image_recognition/requirements.txt
COPY obesity_prediction/requirements.txt ./obesity_prediction/requirements.txt
COPY web/requirements.txt ./web/requirements.txt

RUN pip install --no-cache-dir -r web/requirements.txt

# 複製整個專案（包含 web/、image_recognition/、obesity_prediction/）
COPY . .

# 切換到 web 資料夾，並綁定 Hugging Face 預設的 7860 port
WORKDIR /app/web
EXPOSE 7860

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
