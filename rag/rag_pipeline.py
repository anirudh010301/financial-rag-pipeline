# ============================================================
# rag_pipeline.py
# This is the core RAG pipeline that:
# 1. Takes a user question
# 2. Searches ChromaDB for relevant SEC filing chunks
# 3. Passes those chunks to Llama 3 as context
# 4. Returns an accurate answer based on real filings
# ============================================================

import os
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from dotenv import load_dotenv
import sys
import os
sys.path.append(os.path.dirname(__file__))
from llm import call_llm

# ============================================================
# STEP 1: Load environment variables
# ============================================================
load_dotenv()

# ============================================================
# STEP 2: Configuration
# ============================================================
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectordb", "chroma_db"))
COLLECTION_NAME = "sec_filings"

# How many relevant chunks to retrieve for each question
# More chunks = more context = better answers but slower
NUM_RESULTS = 5

# ============================================================
# STEP 3: Initialize ChromaDB connection
# ============================================================
def get_collection():
    """
    Connects to our existing ChromaDB collection
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    embedding_function = ONNXMiniLM_L6_V2()

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

    return collection


# ============================================================
# STEP 4: Retrieve relevant chunks from ChromaDB
# ============================================================
def retrieve_chunks(collection, question, ticker=None, n_results=NUM_RESULTS):
    """
    Searches ChromaDB for chunks most relevant to the question.

    If ticker is provided, only searches that company's filings.
    If ticker is None, searches all companies.
    """

    # Build the where filter
    where = None
    if ticker:
        where = {"ticker": ticker}

    # Search ChromaDB for similar chunks
    results = collection.query(
        query_texts=[question],
        n_results=n_results,
        where=where
    )

    # Extract chunks and their metadata
    chunks = []
    for doc, metadata in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        chunks.append({
            "text": doc,
            "ticker": metadata["ticker"],
            "company_name": metadata["company_name"],
            "filing_type": metadata["filing_type"],
            "sector": metadata["sector"]
        })

    return chunks


# ============================================================
# STEP 5: Build the prompt with context
# ============================================================
def build_prompt(question, chunks):
    """
    Builds a prompt that includes the relevant SEC filing
    chunks as context for Llama 3 to answer from.

    This is the key to RAG — we're giving the LLM
    real document content to base its answer on.
    """

    # Format the context from retrieved chunks
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"""
Source {i+1}: {chunk['company_name']} ({chunk['ticker']}) - {chunk['filing_type']}
{chunk['text']}
---
"""

    # Build the full prompt
    prompt = f"""Based on the following SEC filing excerpts, answer the question accurately.
Only use information from the provided sources. If the answer is not in the sources, say so.

SEC FILING EXCERPTS:
{context}

QUESTION: {question}

ANSWER:"""

    return prompt


# ============================================================
# STEP 6: Q&A function
# ============================================================
def answer_question(question, ticker=None):
    """
    Main Q&A function that:
    1. Retrieves relevant chunks from ChromaDB
    2. Builds a prompt with those chunks as context
    3. Gets an answer from Llama 3
    4. Returns the answer with sources
    """

    print(f"\n🔍 Question: {question}")
    if ticker:
        print(f"📊 Searching: {ticker} filings only")
    else:
        print(f"📊 Searching: All company filings")

    # Step 1: Retrieve relevant chunks
    collection = get_collection()
    chunks = retrieve_chunks(collection, question, ticker=ticker)

    print(f"✅ Found {len(chunks)} relevant chunks")

    # Step 2: Build prompt with context
    prompt = build_prompt(question, chunks)

    # Step 3: Get answer from Llama 3
    system_prompt = """You are an expert financial analyst specializing in SEC filings.
Answer questions accurately based only on the provided SEC filing excerpts.
Be concise, factual, and cite specific details from the documents when possible.
If information is not available in the provided excerpts, clearly state that."""

    print("🤔 Llama 3 is thinking...")
    answer = call_llm(prompt, system_prompt=system_prompt)

    # Step 4: Return answer with sources
    sources = list(set([
        f"{chunk['company_name']} ({chunk['ticker']}) - {chunk['filing_type']}"
        for chunk in chunks
    ]))

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "chunks_used": len(chunks)
    }


# ============================================================
# STEP 7: Summarization function
# ============================================================
def summarize_filing(ticker, filing_type="10-K"):
    """
    Generates a summary of a company's SEC filing
    by retrieving key chunks and asking Llama 3 to summarize
    """

    print(f"\n📄 Summarizing {filing_type} for {ticker}...")

    # Retrieve chunks for this specific filing
    collection = get_collection()
    chunks = retrieve_chunks(
        collection,
        f"business overview financial performance risks",
        ticker=ticker,
        n_results=5
    )

    # Build summarization prompt
    context = "\n---\n".join([chunk["text"] for chunk in chunks])

    prompt = f"""Based on these SEC filing excerpts from {ticker}, provide a concise summary covering:
1. Business overview
2. Key financial highlights
3. Main risk factors
4. Future outlook

SEC FILING EXCERPTS:
{context}

SUMMARY:"""

    system_prompt = """You are an expert financial analyst. 
Provide clear, concise summaries of SEC filings that would be useful for investors.
Focus on the most important information."""

    print("🤔 Generating summary...")
    summary = call_llm(prompt, system_prompt=system_prompt)

    return {
        "ticker": ticker,
        "filing_type": filing_type,
        "summary": summary,
        "chunks_used": len(chunks)
    }


# ============================================================
# STEP 8: Test the RAG pipeline
# ============================================================
def test_rag():
    """Tests the full RAG pipeline with sample questions"""

    print("🚀 Testing RAG Pipeline...")
    print("=" * 60)

    # Test 1: Q&A about a specific company
    result1 = answer_question(
        "What are the main risks mentioned by Apple?",
        ticker="AAPL"
    )
    print(f"\n✅ Answer:\n{result1['answer']}")
    print(f"\n📚 Sources: {result1['sources']}")

    print("\n" + "=" * 60)

    # Test 2: Q&A across all companies
    result2 = answer_question(
        "Which companies mention AI as a risk factor?"
    )
    print(f"\n✅ Answer:\n{result2['answer']}")
    print(f"\n📚 Sources: {result2['sources']}")

    print("\n" + "=" * 60)

    # Test 3: Summarize a filing
    result3 = summarize_filing("MSFT", "10-K")
    print(f"\n✅ Summary:\n{result3['summary']}")


# ============================================================
# Run the test
# ============================================================
if __name__ == "__main__":
    test_rag()