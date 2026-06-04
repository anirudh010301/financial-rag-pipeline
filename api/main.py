# ============================================================
# main.py
# FastAPI REST API for our Financial RAG Pipeline
# This creates HTTP endpoints that the Streamlit dashboard
# and any other client can call to get answers from our RAG
# ============================================================

import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from rag.rag_pipeline import answer_question, summarize_filing
from rag.comparison import compare_companies, compare_all_companies
from sentiment.sentiment_analyzer import analyze_company_sentiment

# ============================================================
# STEP 1: Initialize FastAPI app
# ============================================================
app = FastAPI(
    title="Financial RAG Pipeline API",
    description="An AI-powered API for analyzing SEC filings using RAG and Llama 3",
    version="1.0.0"
)

# ============================================================
# STEP 2: Add CORS middleware
# CORS allows our Streamlit dashboard to call this API
# from a different port without being blocked
# ============================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],      # Allow all HTTP methods
    allow_headers=["*"],      # Allow all headers
)

# ============================================================
# STEP 3: Define our companies list
# ============================================================
COMPANIES = [
    {"ticker": "AAPL",  "name": "Apple Inc.",           "sector": "Technology"},
    {"ticker": "GOOGL", "name": "Alphabet Inc.",         "sector": "Technology"},
    {"ticker": "MSFT",  "name": "Microsoft Corporation", "sector": "Technology"},
    {"ticker": "AMZN",  "name": "Amazon.com Inc.",       "sector": "E-Commerce"},
    {"ticker": "META",  "name": "Meta Platforms Inc.",   "sector": "Social Media"},
    {"ticker": "NVDA",  "name": "NVIDIA Corporation",    "sector": "Semiconductors"},
    {"ticker": "TSLA",  "name": "Tesla Inc.",            "sector": "Automotive"},
    {"ticker": "JPM",   "name": "JPMorgan Chase & Co.",  "sector": "Banking"},
    {"ticker": "JNJ",   "name": "Johnson & Johnson",     "sector": "Healthcare"},
    {"ticker": "V",     "name": "Visa Inc.",             "sector": "Fintech"},
]

# ============================================================
# STEP 4: Define request/response models using Pydantic
# Pydantic validates that incoming requests have the right format
# ============================================================

class QuestionRequest(BaseModel):
    """Request model for asking a question"""
    question: str
    ticker: Optional[str] = None  # Optional — if None searches all companies

class SummarizeRequest(BaseModel):
    """Request model for summarizing a filing"""
    ticker: str
    filing_type: Optional[str] = "10-K"

class CompareRequest(BaseModel):
    """Request model for comparing two companies"""
    ticker1: str
    ticker2: str
    topic: str

class CompareAllRequest(BaseModel):
    """Request model for comparing all companies"""
    topic: str
    tickers: Optional[List[str]] = None

class SentimentRequest(BaseModel):
    """Request model for sentiment analysis"""
    ticker: str

# ============================================================
# STEP 5: Define API endpoints
# ============================================================

# --- Health Check ---
@app.get("/")
def health_check():
    """
    Health check endpoint.
    Returns API status and current timestamp.
    Used to verify the API is running correctly.
    """
    return {
        "status": "healthy",
        "message": "Financial RAG Pipeline API is running",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

# --- List Companies ---
@app.get("/companies")
def get_companies():
    """
    Returns the list of all companies we have SEC filings for.
    The Streamlit dashboard uses this to populate dropdowns.
    """
    return {
        "companies": COMPANIES,
        "total": len(COMPANIES)
    }

# --- Ask a Question ---
@app.post("/question")
def ask_question(request: QuestionRequest):
    """
    Main Q&A endpoint.
    Takes a question and optional ticker, returns an answer
    based on relevant SEC filing chunks.
    """
    try:
        print(f"📥 Question received: {request.question}")

        result = answer_question(
            question=request.question,
            ticker=request.ticker
        )

        return {
            "status": "success",
            "question": result["question"],
            "answer": result["answer"],
            "sources": result["sources"],
            "chunks_used": result["chunks_used"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Summarize Filing ---
@app.post("/summarize")
def summarize(request: SummarizeRequest):
    """
    Summarization endpoint.
    Takes a ticker and filing type, returns a structured summary.
    """
    try:
        print(f"📥 Summary request for: {request.ticker} {request.filing_type}")

        result = summarize_filing(
            ticker=request.ticker,
            filing_type=request.filing_type
        )

        return {
            "status": "success",
            "ticker": result["ticker"],
            "filing_type": result["filing_type"],
            "summary": result["summary"],
            "chunks_used": result["chunks_used"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Compare Two Companies ---
@app.post("/compare")
def compare(request: CompareRequest):
    """
    Company comparison endpoint.
    Takes two tickers and a topic, returns a detailed comparison.
    """
    try:
        print(f"📥 Comparison request: {request.ticker1} vs {request.ticker2}")

        result = compare_companies(
            ticker1=request.ticker1,
            ticker2=request.ticker2,
            topic=request.topic
        )

        return {
            "status": "success",
            "ticker1": result["ticker1"],
            "company1": result["company1"],
            "ticker2": result["ticker2"],
            "company2": result["company2"],
            "topic": result["topic"],
            "comparison": result["comparison"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Compare All Companies ---
@app.post("/compare-all")
def compare_all(request: CompareAllRequest):
    """
    Multi-company comparison endpoint.
    Takes a topic and optional list of tickers.
    """
    try:
        print(f"📥 Multi-company comparison: {request.topic}")

        result = compare_all_companies(
            topic=request.topic,
            tickers=request.tickers
        )

        return {
            "status": "success",
            "topic": result["topic"],
            "companies_compared": result["companies_compared"],
            "comparison": result["comparison"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Sentiment Analysis ---
@app.post("/sentiment")
def sentiment(request: SentimentRequest):
    """
    Sentiment analysis endpoint.
    Takes a ticker and returns sentiment scores for that company.
    """
    try:
        print(f"📥 Sentiment request for: {request.ticker}")

        # Find company info
        company = next(
            (c for c in COMPANIES if c["ticker"] == request.ticker),
            {"ticker": request.ticker, "name": request.ticker, "sector": "Unknown"}
        )

        result = analyze_company_sentiment(company)

        if not result:
            raise HTTPException(
                status_code=404,
                detail=f"No data found for ticker {request.ticker}"
            )

        return {
            "status": "success",
            "ticker": result["ticker"],
            "company_name": result["company_name"],
            "overall_sentiment": result["overall_sentiment"],
            "average_score": result["average_score"],
            "sentiment_counts": result["sentiment_counts"]
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# Pipeline trigger endpoints for Airflow
# ============================================================
import subprocess
import sys

@app.post("/pipeline/download")
def trigger_download():
    """Triggers SEC filing download"""
    try:
        sys.path.insert(0, "/app")
        from ingestion.sec_downloader import main
        main()
        return {"status": "success", "message": "Download complete"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/pipeline/process")
def trigger_process():
    """Triggers document processing"""
    try:
        sys.path.insert(0, "/app")
        from processing.document_processor import main
        main()
        return {"status": "success", "message": "Processing complete"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/pipeline/embed")
def trigger_embed():
    """Triggers embedding update"""
    try:
        sys.path.insert(0, "/app")
        from vectordb.embed_and_store import main
        main()
        return {"status": "success", "message": "Embedding complete"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))