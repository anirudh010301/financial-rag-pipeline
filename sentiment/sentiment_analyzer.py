# ============================================================
# sentiment_analyzer.py
# This script analyzes the sentiment of SEC filings
# using Llama 3 to detect positive, negative, and neutral tone
# ============================================================

import os
import json
import sys
from datetime import datetime
from dotenv import load_dotenv

# Add parent directory to path so we can import from rag
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from rag.llm import call_llm

# ============================================================
# STEP 1: Load environment variables
# ============================================================
load_dotenv()

# ============================================================
# STEP 2: Configuration
# ============================================================
PROCESSED_DIR = "processing/processed_chunks"
SENTIMENT_OUTPUT_DIR = "sentiment/results"

# Our 10 companies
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
# STEP 3: Create output directory
# ============================================================
def create_directories():
    os.makedirs(SENTIMENT_OUTPUT_DIR, exist_ok=True)
    print(f"✅ Directory created: {SENTIMENT_OUTPUT_DIR}")


# ============================================================
# STEP 4: Analyze sentiment of a single chunk
# ============================================================
def analyze_chunk_sentiment(text, company_name):
    """
    Uses Llama 3 to analyze the sentiment of a text chunk.
    Uses simple line-by-line format instead of JSON
    to avoid parsing issues.
    """

    prompt = f"""Analyze the sentiment of this SEC filing excerpt from {company_name}.

SEC FILING EXCERPT:
{text[:1000]}

Respond with ONLY these three lines, nothing else:
SENTIMENT: positive or negative or neutral
SCORE: a number from -1.0 to 1.0
REASON: one sentence explanation"""

    system_prompt = """You are a financial sentiment analyzer.
Analyze SEC filing text and return sentiment in the exact format requested.
Be precise and focus on financial implications."""

    try:
        response = call_llm(prompt, system_prompt=system_prompt, temperature=0.0)
        lines = response.strip().split("\n")

        sentiment = "neutral"
        score = 0.0
        reason = "no reason provided"
        key_phrase = "n/a"

        for line in lines:
            if line.startswith("SENTIMENT:"):
                sentiment = line.replace("SENTIMENT:", "").strip().lower()
            elif line.startswith("SCORE:"):
                try:
                    score = float(line.replace("SCORE:", "").strip())
                except:
                    score = 0.0
            elif line.startswith("REASON:"):
                reason = line.replace("REASON:", "").strip()

        return {
            "sentiment": sentiment,
            "score": score,
            "key_phrase": key_phrase,
            "reason": reason
        }

    except Exception as e:
        return {
            "sentiment": "neutral",
            "score": 0.0,
            "key_phrase": "error",
            "reason": str(e)
        }


# ============================================================
# STEP 5: Analyze sentiment for an entire company
# ============================================================
def analyze_company_sentiment(company):
    """
    Analyzes sentiment across all chunks for a company
    and produces an overall sentiment report
    """
    ticker = company["ticker"]
    name = company["name"]

    print(f"\n📊 Analyzing sentiment for {name} ({ticker})...")

    # Load chunks for this company
    chunk_file = os.path.join(PROCESSED_DIR, f"{ticker}_chunks.json")

    if not os.path.exists(chunk_file):
        print(f"  ⚠️ No chunks found for {ticker}")
        return None

    with open(chunk_file, "r") as f:
        chunks = json.load(f)

    # Skip first 2 chunks (table of contents) and take next 5
    # First chunks are usually headers/table of contents not real content
    sample_chunks = chunks[2:7] if len(chunks) > 7 else chunks

    chunk_results = []
    for i, chunk in enumerate(sample_chunks):
        print(f"  Analyzing chunk {i+1}/{len(sample_chunks)}...")
        result = analyze_chunk_sentiment(chunk["text"], name)
        result["chunk_id"] = chunk["chunk_id"]
        result["filing_type"] = chunk["filing_type"]
        chunk_results.append(result)

    # Calculate overall sentiment
    scores = [r["score"] for r in chunk_results]
    avg_score = sum(scores) / len(scores) if scores else 0

    # Determine overall sentiment label
    if avg_score > 0.2:
        overall_sentiment = "positive"
    elif avg_score < -0.2:
        overall_sentiment = "negative"
    else:
        overall_sentiment = "neutral"

    # Count sentiments
    sentiment_counts = {
        "positive": len([r for r in chunk_results if r["sentiment"] == "positive"]),
        "negative": len([r for r in chunk_results if r["sentiment"] == "negative"]),
        "neutral": len([r for r in chunk_results if r["sentiment"] == "neutral"])
    }

    # Build final report
    report = {
        "ticker": ticker,
        "company_name": name,
        "sector": company["sector"],
        "overall_sentiment": overall_sentiment,
        "average_score": round(avg_score, 3),
        "sentiment_counts": sentiment_counts,
        "chunk_results": chunk_results,
        "analyzed_at": datetime.now().isoformat()
    }

    return report


# ============================================================
# STEP 6: Save sentiment report
# ============================================================
def save_report(report, ticker):
    """Saves sentiment report to JSON file"""
    output_path = os.path.join(SENTIMENT_OUTPUT_DIR, f"{ticker}_sentiment.json")

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"  ✅ Saved sentiment report to {output_path}")


# ============================================================
# STEP 7: Main function
# ============================================================
def main():
    print("🚀 Starting sentiment analysis...")
    create_directories()

    all_results = []

    for company in COMPANIES:
        report = analyze_company_sentiment(company)

        if report:
            save_report(report, company["ticker"])
            all_results.append({
                "ticker": report["ticker"],
                "company_name": report["company_name"],
                "overall_sentiment": report["overall_sentiment"],
                "average_score": report["average_score"]
            })

    # Print summary table
    print("\n" + "=" * 60)
    print("📊 SENTIMENT ANALYSIS SUMMARY")
    print("=" * 60)
    for result in all_results:
        emoji = "📈" if result["overall_sentiment"] == "positive" else "📉" if result["overall_sentiment"] == "negative" else "➡️"
        print(f"{emoji} {result['company_name']:30} {result['overall_sentiment']:10} (score: {result['average_score']})")

    print("\n🎉 Sentiment analysis complete!")


# ============================================================
# Run the script
# ============================================================
if __name__ == "__main__":
    main()