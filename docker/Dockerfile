# ============================================================
# Dockerfile
# Main application image for FastAPI and Streamlit
# ============================================================

# Start from Python 3.12
FROM python:3.12-slim

# Set working directory inside container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY dashboard/requirements.txt ./dashboard/requirements.txt

# Install Python packages for dashboard
# Install Python packages
RUN pip install --no-cache-dir \
    fastapi==0.109.2 \
    uvicorn==0.27.1 \
    streamlit==1.38.0 \
    plotly==5.18.0 \
    pandas==2.2.0 \
    python-dotenv==1.0.1 \
    requests==2.31.0 \
    psycopg2-binary==2.9.9 \
    chromadb==0.4.22 \
    ollama==0.1.7 \
    numpy==1.26.4 \
    fastembed \
    sec-edgar-downloader==5.1.0 \
    beautifulsoup4==4.12.3 \
    lxml==5.1.0

# Copy all project files
COPY . .

# Expose ports
EXPOSE 8000 8501