FROM python:3.12-slim
RUN pip install --no-cache-dir aiohttp==3.10.11
WORKDIR /app
COPY corpus.py app.py ./
COPY static ./static
ENV DATA_DIR=/data PORT=8090
EXPOSE 8090
CMD ["python", "-u", "app.py"]
