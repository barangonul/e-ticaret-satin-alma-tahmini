# 1. Aşama: Bilgisayardan hafif ve kararlı bir Python işletim sistemi resmi çekiyoruz
FROM python:3.12-slim

# 2. Aşama: Konteynerın içinde çalışacağımız ana klasörü belirliyoruz
WORKDIR /app

# 3. Aşama: Sistem güncellemelerini yapıp, C++ bağımlılıkları (XGBoost/LightGBM için) yüklüyoruz
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. Aşama: Bağımlılık listemizi içeri kopyalayıp cache bırakmadan kuruyoruz
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Aşama: Projemizin tüm klasör yapısını konteynerın içine aktarıyoruz
COPY . .

# 6. Aşama: Streamlit'in internete açılacağı kapıyı (Port) tanımlıyoruz
EXPOSE 8501

# 7. Aşama: Konteyner ayağa kalktığı an Streamlit uygulamasını otomatik başlatıyoruz
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]