# 📊 Financial Intelligence RAG Pipeline

An end-to-end AI-powered financial intelligence pipeline that ingests real SEC filings from EDGAR, processes and embeds them into a vector database, and serves intelligent Q&A, summarization, and company comparison through a FastAPI + Streamlit interface powered by a local Llama 3 LLM — fully orchestrated by Airflow and containerized with Docker.

---

## 🏗️ Architecture

SEC EDGAR API
↓
Python Ingestion
↓
Document Processing & Chunking
↓
ChromaDB Vector Database
↓
Llama 3 (Local LLM via Ollama)
↓
FastAPI REST Layer
↓
Streamlit Dashboard
↑
Apache Airflow (Daily Orchestration)
Docker & Docker Compose (Full Stack)

---

## 🛠️ Tech Stack

| Layer               | Tool                      | Purpose                           |
| ------------------- | ------------------------- | --------------------------------- |
| Data Source         | `SEC EDGAR API`           | Free official SEC filings         |
| Ingestion           | `Python`                  | Downloads and processes filings   |
| Document Processing | `Custom Text Splitter`    | Chunks documents for embedding    |
| Vector Database     | `ChromaDB`                | Stores and searches embeddings    |
| Embedding Model     | `ONNXMiniLM-L6-v2`        | Converts text to vectors locally  |
| LLM                 | `Ollama + Llama 3`        | Free local LLM for Q&A            |
| Sentiment Analysis  | `Llama 3`                 | Detects filing tone and sentiment |
| API Layer           | `FastAPI`                 | REST API serving all features     |
| Orchestration       | `Apache Airflow`          | Schedules daily pipeline          |
| Interface           | `Streamlit`               | Interactive dashboard             |
| Containerization    | `Docker & Docker Compose` | Runs entire stack                 |
| Version Control     | `Git & GitHub`            | Hosts project publicly            |

---

## 📊 Dashboard Features

- 💬 **Q&A Chat** — Ask any question about SEC filings
- 📄 **Filing Summarizer** — Get instant AI summaries
- 🔍 **Company Comparison** — Compare two companies side by side
- 📈 **Sentiment Analysis** — Detect tone of SEC filings

---

## 🏢 Companies Tracked

| Ticker  | Company               | Sector         |
| ------- | --------------------- | -------------- |
| `AAPL`  | Apple Inc.            | Technology     |
| `GOOGL` | Alphabet Inc.         | Technology     |
| `MSFT`  | Microsoft Corporation | Technology     |
| `AMZN`  | Amazon.com Inc.       | E-Commerce     |
| `META`  | Meta Platforms Inc.   | Social Media   |
| `NVDA`  | NVIDIA Corporation    | Semiconductors |
| `TSLA`  | Tesla Inc.            | Automotive     |
| `JPM`   | JPMorgan Chase & Co.  | Banking        |
| `JNJ`   | Johnson & Johnson     | Healthcare     |
| `V`     | Visa Inc.             | Fintech        |

---

## ⚙️ API Endpoints

| Method | Endpoint             | Purpose                     |
| ------ | -------------------- | --------------------------- |
| `GET`  | `/`                  | Health check                |
| `GET`  | `/companies`         | List all companies          |
| `POST` | `/question`          | Ask a question using RAG    |
| `POST` | `/summarize`         | Summarize a SEC filing      |
| `POST` | `/compare`           | Compare two companies       |
| `POST` | `/compare-all`       | Compare all companies       |
| `POST` | `/sentiment`         | Get sentiment scores        |
| `POST` | `/pipeline/download` | Trigger SEC download        |
| `POST` | `/pipeline/process`  | Trigger document processing |
| `POST` | `/pipeline/embed`    | Trigger embedding update    |

---

## 📁 Project Structure

financial-rag-pipeline/
│
├── ingestion/
│ └── sec_downloader.py # SEC EDGAR download script
├── processing/
│ └── document_processor.py # Document chunking script
├── vectordb/
│ └── embed_and_store.py # ChromaDB embedding script
├── rag/
│ ├── llm.py # Ollama + Llama 3 connection
│ ├── rag_pipeline.py # Q&A and summarization
│ └── comparison.py # Company comparison
├── sentiment/
│ └── sentiment_analyzer.py # Sentiment analysis
├── api/
│ └── main.py # FastAPI REST layer
├── dashboard/
│ └── app.py # Streamlit dashboard
├── dags/
│ └── rag_pipeline_dag.py # Airflow DAG
├── docker/
│ ├── docker-compose.yml # Full stack Docker config
│ ├── Dockerfile # FastAPI + Streamlit image
│ ├── Dockerfile.airflow # Custom Airflow image
│ └── init.sql # PostgreSQL init script
├── .env # Environment variables
├── requirements.txt # Python dependencies
└── README.md # Project documentation

---

## 🚀 How to Run

### Prerequisites

- Docker Desktop installed and running
- Ollama installed with Llama 3 model
- At least 8GB RAM allocated to Docker

### 1. Install Ollama and pull Llama 3

```bash
# Download from https://ollama.com
ollama pull llama3
```

### 2. Clone the repository

```bash
git clone https://github.com/anirudhadda/financial-rag-pipeline.git
cd financial-rag-pipeline
```

### 3. Create your `.env` file

```bash
touch .env
```

Add:
SEC_USER_AGENT=YourName your@email.com
CHROMA_DB_PATH=./vectordb/chroma_db
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

### 4. Start the entire stack

```bash
docker-compose -f docker/docker-compose.yml up -d
```

### 5. Run the pipeline

```bash
curl -X POST http://localhost:8000/pipeline/download
curl -X POST http://localhost:8000/pipeline/process
curl -X POST http://localhost:8000/pipeline/embed
```

### 6. Access the services

| Service             | URL                        | Credentials   |
| ------------------- | -------------------------- | ------------- |
| Streamlit Dashboard | http://localhost:8501      | —             |
| FastAPI Docs        | http://localhost:8000/docs | —             |
| Airflow UI          | http://localhost:8081      | admin / admin |

---

## 🔄 Airflow DAG

The pipeline runs automatically every day at midnight:
download_sec_filings → process_documents → update_embeddings

Each task calls a FastAPI endpoint — clean separation of concerns.

---

## 🐛 Known Issues & Fixes

| Issue                           | Fix                                                       |
| ------------------------------- | --------------------------------------------------------- |
| ChromaDB build error in Docker  | Used lightweight Airflow image, moved pipeline to FastAPI |
| Ollama not accessible in Docker | Used `host.docker.internal` to connect to Mac's Ollama    |
| LangChain import errors         | Replaced with custom text splitter                        |
| numpy/packaging conflicts       | Pinned specific versions                                  |
| Large SEC filings freezing      | Limited text to 100,000 chars per filing                  |

---

## 👤 Author

**Anirudh Adda**
