# ============================================================
# rag_pipeline_dag.py
# Airflow DAG for our Financial RAG Pipeline
# Uses HTTP requests to trigger FastAPI endpoints
# This is the production-grade approach — Airflow orchestrates,
# FastAPI executes. Clean separation of concerns.
# ============================================================

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import requests

# ============================================================
# FastAPI URL
# Inside Docker, services talk to each other by service name
# ============================================================
FASTAPI_URL = "http://fastapi:8000"

# ============================================================
# Default arguments
# ============================================================
default_args = {
    'owner': 'financial-rag-pipeline',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5)
}

# ============================================================
# Task functions — call FastAPI endpoints
# ============================================================
def download_filings():
    """Triggers SEC filing download via FastAPI"""
    response = requests.post(f"{FASTAPI_URL}/pipeline/download", timeout=600)
    response.raise_for_status()
    print(f"✅ Download complete: {response.json()}")

def process_documents():
    """Triggers document processing via FastAPI"""
    response = requests.post(f"{FASTAPI_URL}/pipeline/process", timeout=600)
    response.raise_for_status()
    print(f"✅ Processing complete: {response.json()}")

def update_embeddings():
    """Triggers embedding update via FastAPI"""
    response = requests.post(f"{FASTAPI_URL}/pipeline/embed", timeout=600)
    response.raise_for_status()
    print(f"✅ Embedding complete: {response.json()}")

# ============================================================
# Define the DAG
# ============================================================
with DAG(
    dag_id='financial_rag_pipeline',
    default_args=default_args,
    description='Daily pipeline to ingest SEC filings and update embeddings',
    schedule='0 0 * * *',
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['rag', 'sec', 'financial']
) as dag:

    # Task 1: Download SEC filings
    task_download = PythonOperator(
        task_id='download_sec_filings',
        python_callable=download_filings
    )

    # Task 2: Process documents
    task_process = PythonOperator(
        task_id='process_documents',
        python_callable=process_documents
    )

    # Task 3: Update embeddings
    task_embed = PythonOperator(
        task_id='update_embeddings',
        python_callable=update_embeddings
    )

    # Task order
    task_download >> task_process >> task_embed