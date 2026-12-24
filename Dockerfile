FROM python:3.12-slim
WORKDIR /demo
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV OMP_NUM_THREADS=2
RUN python train.py
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
