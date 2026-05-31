# ============================================================
# comparison.py
# This script compares SEC filings across companies
# and detects changes between filings using Llama 3
# ============================================================

import os
import json
import sys
from datetime import datetime
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from rag.llm import call_llm

# ============================================================
# STEP 1: Load environment variables
# ============================================================
load_dotenv()

# ============================================================
# STEP 2: Configuration
# ============================================================
CHROMA_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "vectordb", "chroma_db"
)
COLLECTION_NAME = "sec_filings"
COMPARISON_OUTPUT_DIR = "rag/comparison_results"

# ============================================================
# STEP 3: Create output directory
# ============================================================
def create_directories():
    os.makedirs(COMPARISON_OUTPUT_DIR, exist_ok=True)
    print(f"✅ Directory created: {COMPARISON_OUTPUT_DIR}")


# ============================================================
# STEP 4: Get ChromaDB collection
# ============================================================
def get_collection():
    """Connects to our existing ChromaDB collection"""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    embedding_function = ONNXMiniLM_L6_V2()
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )
    return collection


# ============================================================
# STEP 5: Retrieve chunks for a specific company
# ============================================================
def get_company_chunks(collection, ticker, query, n_results=3):
    """
    Retrieves the most relevant chunks for a company
    based on a specific query
    """
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where={"ticker": ticker}
    )

    chunks = []
    for doc, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        chunks.append({
            "text": doc,
            "ticker": metadata["ticker"],
            "company_name": metadata["company_name"],
            "filing_type": metadata["filing_type"]
        })

    return chunks


# ============================================================
# STEP 6: Compare two companies
# ============================================================
def compare_companies(ticker1, ticker2, topic):
    """
    Compares two companies on a specific topic using
    their SEC filing content
    """
    print(f"\n🔍 Comparing {ticker1} vs {ticker2} on: {topic}")

    collection = get_collection()

    # Get relevant chunks for both companies
    chunks1 = get_company_chunks(collection, ticker1, topic)
    chunks2 = get_company_chunks(collection, ticker2, topic)

    # Format context for each company
    context1 = "\n".join([chunk["text"][:500] for chunk in chunks1])
    context2 = "\n".join([chunk["text"][:500] for chunk in chunks2])

    company1_name = chunks1[0]["company_name"] if chunks1 else ticker1
    company2_name = chunks2[0]["company_name"] if chunks2 else ticker2

    # Build comparison prompt
    prompt = f"""Compare {company1_name} and {company2_name} on the topic of: {topic}

{company1_name} SEC FILING EXCERPTS:
{context1}

{company2_name} SEC FILING EXCERPTS:
{context2}

Provide a structured comparison covering:
1. How {company1_name} addresses this topic
2. How {company2_name} addresses this topic
3. Key similarities
4. Key differences
5. Which company appears stronger on this topic and why

Be specific and cite details from the filings."""

    system_prompt = """You are an expert financial analyst comparing SEC filings.
Provide clear, objective comparisons based only on the provided filing excerpts.
Be specific and insightful."""

    print("🤔 Llama 3 is analyzing...")
    comparison = call_llm(prompt, system_prompt=system_prompt)

    result = {
        "ticker1": ticker1,
        "company1": company1_name,
        "ticker2": ticker2,
        "company2": company2_name,
        "topic": topic,
        "comparison": comparison,
        "analyzed_at": datetime.now().isoformat()
    }

    return result


# ============================================================
# STEP 7: Multi-company comparison
# ============================================================
def compare_all_companies(topic, tickers=None):
    """
    Compares all companies on a specific topic
    """
    if tickers is None:
        tickers = ["AAPL", "GOOGL", "MSFT", "AMZN", "META",
                   "NVDA", "TSLA", "JPM", "JNJ", "V"]

    print(f"\n🔍 Comparing all companies on: {topic}")

    collection = get_collection()

    # Get relevant chunks for all companies
    all_contexts = {}
    for ticker in tickers:
        chunks = get_company_chunks(collection, ticker, topic, n_results=2)
        if chunks:
            all_contexts[ticker] = {
                "name": chunks[0]["company_name"],
                "text": "\n".join([chunk["text"][:300] for chunk in chunks])
            }

    # Build multi-company comparison prompt
    context_text = ""
    for ticker, data in all_contexts.items():
        context_text += f"\n{data['name']} ({ticker}):\n{data['text']}\n---"

    prompt = f"""Based on SEC filing excerpts from multiple companies, compare them on: {topic}

SEC FILING EXCERPTS:
{context_text}

Provide:
1. A ranking of companies from strongest to weakest on this topic
2. Key observations for each company
3. Overall industry trends you notice
4. Which companies stand out and why"""

    system_prompt = """You are an expert financial analyst comparing multiple companies.
Provide clear rankings and observations based only on the provided SEC filing excerpts."""

    print("🤔 Llama 3 is analyzing all companies...")
    comparison = call_llm(prompt, system_prompt=system_prompt)

    result = {
        "topic": topic,
        "companies_compared": list(all_contexts.keys()),
        "comparison": comparison,
        "analyzed_at": datetime.now().isoformat()
    }

    return result


# ============================================================
# STEP 8: Save comparison result
# ============================================================
def save_comparison(result, filename):
    """Saves comparison result to JSON file"""
    output_path = os.path.join(COMPARISON_OUTPUT_DIR, filename)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"✅ Saved comparison to {output_path}")


# ============================================================
# STEP 9: Test the comparison pipeline
# ============================================================
def test_comparison():
    """Tests the comparison pipeline"""

    print("🚀 Testing Company Comparison Pipeline...")
    print("=" * 60)

    # Test 1: Compare two companies
    result1 = compare_companies(
        "AAPL", "MSFT",
        "artificial intelligence and technology strategy"
    )
    print(f"\n✅ Comparison Result:\n{result1['comparison']}")
    save_comparison(result1, "AAPL_vs_MSFT_AI.json")

    print("\n" + "=" * 60)

    # Test 2: Compare all companies on a topic
    result2 = compare_all_companies(
        "risk factors and challenges",
        tickers=["AAPL", "GOOGL", "MSFT", "NVDA", "TSLA"]
    )
    print(f"\n✅ Multi-Company Comparison:\n{result2['comparison']}")
    save_comparison(result2, "all_companies_risks.json")

    print("\n🎉 Comparison analysis complete!")


# ============================================================
# Run the test
# ============================================================
if __name__ == "__main__":
    create_directories()
    test_comparison()