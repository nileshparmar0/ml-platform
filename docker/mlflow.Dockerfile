FROM python:3.11-slim

RUN pip install --no-cache-dir \
    mlflow==2.17.2 \
    psycopg2-binary==2.9.9 \
    boto3==1.35.36

EXPOSE 5000
