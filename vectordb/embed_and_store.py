# ============================================================
# embed_and_store.py
# This script takes our processed chunks, converts them
# into embeddings and stores them in ChromaDB
# ============================================================

import os
import json
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

# ============================================================
# STEP 1: Load environment variables
# ============================================================
load_dotenv()

# ============================================================
# STEP 2: Configuration
# ============================================================

# Path to our processed chunks
PROCESSED_DIR = "processing/processed_chunks"

# Path to store ChromaDB data
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./vectordb/chroma_db")

# ChromaDB collection name
COLLECTION_NAME = "sec_filings"

# How many chunks to process at once
# Larger batch = faster but uses more memory
BATCH_SIZE = 100

# Our 10 companies
TICKERS = ["AAPL", "GOOGL", "MSFT", "AMZN", "META",
           "NVDA", "TSLA", "JPM", "JNJ", "V"]

# ============================================================
# STEP 3: Initialize ChromaDB
# ============================================================
def initialize_chromadb():
    """
    Creates and returns a ChromaDB client and collection.
    We use FastEmbed which uses ONNX runtime instead of PyTorch
    This works on all Mac architectures without any issues
    """
    print("🔧 Initializing ChromaDB...")

    # Create ChromaDB client with persistent storage
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # Use FastEmbed for embeddings
    # FastEmbed uses ONNX runtime — no PyTorch needed
    # all-MiniLM-L6-v2 converts text into 384-dimensional vectors
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    embedding_function = ONNXMiniLM_L6_V2()

    # Create or get existing collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"description": "SEC filings from 10 major companies"}
    )

    print(f"✅ ChromaDB initialized at: {CHROMA_DB_PATH}")
    print(f"✅ Collection: {COLLECTION_NAME}")

    return client, collection


# ============================================================
# STEP 4: Load chunks from JSON file
# ============================================================
def load_chunks(ticker):
    """
    Loads processed chunks from JSON file for a given ticker
    """
    chunk_file = os.path.join(PROCESSED_DIR, f"{ticker}_chunks.json")

    if not os.path.exists(chunk_file):
        print(f"  ⚠️ No chunks found for {ticker}")
        return []

    with open(chunk_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"  ✅ Loaded {len(chunks):,} chunks for {ticker}")
    return chunks


# ============================================================
# STEP 5: Store chunks in ChromaDB in batches
# ============================================================
def store_chunks(collection, chunks, ticker):
    """
    Stores chunks in ChromaDB in batches.

    ChromaDB expects three things for each chunk:
    1. ids — unique identifier for each chunk
    2. documents — the actual text of each chunk
    3. metadatas — extra information about each chunk
    """
    print(f"  💾 Storing {len(chunks):,} chunks in ChromaDB...")

    # Process chunks in batches to avoid memory issues
    total_stored = 0

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]

        # Extract the three components ChromaDB needs
        ids = [chunk["chunk_id"] for chunk in batch]

        documents = [chunk["text"] for chunk in batch]

        metadatas = [{
            "ticker": chunk["ticker"],
            "company_name": chunk["company_name"],
            "sector": chunk["sector"],
            "filing_type": chunk["filing_type"],
            "filing_id": chunk["filing_id"],
            "chunk_index": chunk["chunk_index"],
            "total_chunks": chunk["total_chunks"],
            "char_count": chunk["char_count"]
        } for chunk in batch]

        # Add to ChromaDB
        # ChromaDB automatically generates embeddings
        # using our embedding function
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

        total_stored += len(batch)

        # Show progress every 1000 chunks
        if total_stored % 1000 == 0:
            print(f"  📊 Stored {total_stored:,} / {len(chunks):,} chunks...")

    print(f"  ✅ Successfully stored {total_stored:,} chunks for {ticker}")
    return total_stored


# ============================================================
# STEP 6: Test the vector database with a sample query
# ============================================================
def test_query(collection):
    """
    Tests the vector database with a sample query
    to make sure everything is working correctly
    """
    print("\n🧪 Testing ChromaDB with a sample query...")

    # Sample question
    query = "What are the main risks for Apple?"

    # Search for similar chunks
    results = collection.query(
        query_texts=[query],   # The question we're asking
        n_results=3,           # Return top 3 most similar chunks
        where={"ticker": "AAPL"}  # Only search Apple chunks
    )

    print(f"Query: '{query}'")
    print(f"Top 3 results:")

    for i, (doc, metadata) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0]
    )):
        print(f"\n  Result {i+1}:")
        print(f"  Company: {metadata['company_name']}")
        print(f"  Filing: {metadata['filing_type']}")
        print(f"  Text preview: {doc[:200]}...")


# ============================================================
# STEP 7: Main function
# ============================================================
def main():
    print("🚀 Starting embedding and storage process...")

    # Initialize ChromaDB
    client, collection = initialize_chromadb()

    total_chunks = 0

    # Process each company
    for ticker in TICKERS:
        print(f"\n📦 Processing {ticker}...")

        # Load chunks
        chunks = load_chunks(ticker)

        if not chunks:
            continue

        # Store in ChromaDB
        stored = store_chunks(collection, chunks, ticker)
        total_chunks += stored

    print(f"\n🎉 Embedding and storage complete!")
    print(f"📊 Total chunks stored in ChromaDB: {total_chunks:,}")

    # Test the database
    test_query(collection)


# ============================================================
# Run the script
# ============================================================
if __name__ == "__main__":
    main()