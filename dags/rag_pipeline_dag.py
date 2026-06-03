# ============================================================
# rag_pipeline_dag.py
# Airflow DAG for our Financial RAG Pipeline
# Uses BashOperator to run scripts as shell commands
# This is more reliable than importing Python functions
# ============================================================

from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta
import os

# ============================================================
# Project root path
# ============================================================
PROJECT_ROOT = "/Users/addaanirudh/Documents/financial-rag-pipeline"
VENV_PYTHON = f"{PROJECT_ROOT}/venv/bin/python"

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

    # ============================================================
    # TASK 1: Download SEC filings
    # ============================================================
    task_download = BashOperator(
        task_id='download_sec_filings',
        bash_command=f'cd {PROJECT_ROOT} && {VENV_PYTHON} ingestion/sec_downloader.py',
        doc_md="Downloads latest SEC filings from EDGAR for all 10 companies"
    )

    # ============================================================
    # TASK 2: Process documents into chunks
    # ============================================================
    task_process = BashOperator(
        task_id='process_documents',
        bash_command=f'cd {PROJECT_ROOT} && {VENV_PYTHON} processing/document_processor.py',
        doc_md="Reads raw SEC filings, cleans text and splits into chunks"
    )

    # ============================================================
    # TASK 3: Update ChromaDB embeddings
    # ============================================================
    task_embed = BashOperator(
        task_id='update_embeddings',
        bash_command=f'cd {PROJECT_ROOT} && {VENV_PYTHON} vectordb/embed_and_store.py',
        doc_md="Converts chunks to embeddings and stores in ChromaDB"
    )

    # ============================================================
    # Task order: download → process → embed
    # ============================================================
    task_download >> task_process >> task_embed