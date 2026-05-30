# ============================================================
# document_processor.py
# This script reads raw SEC filings, extracts clean text,
# and splits them into chunks for embedding
# ============================================================

import os
import json
import re
from pathlib import Path
from datetime import datetime

# ============================================================
# Custom text splitter - no external dependencies needed!
# ============================================================
def split_text(text, chunk_size=5000, chunk_overlap=200):
    """
    Simple and reliable text splitter.
    No infinite loops, no external dependencies.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        # Calculate end of this chunk
        end = min(start + chunk_size, text_length)

        # Extract the chunk
        chunk = text[start:end]

        # Only add non-empty chunks
        if chunk.strip():
            chunks.append(chunk)

        # If we've reached the end, stop
        if end >= text_length:
            break

        # Move forward by chunk_size minus overlap
        start = end - chunk_overlap

    return chunks

# ============================================================
# STEP 1: Configuration
# ============================================================

# Path to our raw filings
RAW_FILINGS_DIR = "ingestion/raw_filings/sec-edgar-filings"

# Path to save processed chunks
PROCESSED_DIR = "processing/processed_chunks"

# Chunk size — how many characters per chunk
# 1000 characters is roughly 200-250 words
CHUNK_SIZE = 5000

# Overlap between chunks — ensures no meaning is lost
# at the boundary between two chunks
CHUNK_OVERLAP = 200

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
# STEP 2: Create output directory
# ============================================================
def create_directories():
    """Creates directory for storing processed chunks"""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    print(f"✅ Directory created: {PROCESSED_DIR}")


# ============================================================
# STEP 3: Extract clean text from raw SEC filing
# ============================================================
def extract_text(file_path):
    """
    Reads a raw SEC filing and extracts clean text
    SEC filings contain a lot of HTML and special characters
    that we need to clean up before processing
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()

        # Remove HTML tags — SEC filings often contain HTML
        clean_text = re.sub(r"<[^>]+>", " ", raw_text)

        # Remove special characters and extra whitespace
        clean_text = re.sub(r"&[a-zA-Z]+;", " ", clean_text)

        # Remove multiple spaces and newlines
        clean_text = re.sub(r"\s+", " ", clean_text)

        # Remove very short lines (less than 10 characters)
        # These are usually page numbers or formatting artifacts
        lines = [line.strip() for line in clean_text.split(".") if len(line.strip()) > 10]
        clean_text = ". ".join(lines)

        # Limit text to first 500,000 characters to avoid memory issues
        # This still gives us plenty of content for each filing
        clean_text = clean_text[:100000]

        return clean_text.strip()

    except Exception as e:
        print(f"⚠️ Error reading file {file_path}: {e}")
        return None


# ============================================================
# STEP 4: Split text into chunks using LangChain
# ============================================================
def chunk_text(text, ticker, filing_type, filing_id):
    """
    Splits a large text into smaller overlapping chunks
    using our custom text splitter
    """
    chunks = split_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    chunked_documents = []
    for i, chunk in enumerate(chunks):
        chunked_documents.append({
            "chunk_id": f"{ticker}_{filing_type}_{filing_id}_{i}",
            "ticker": ticker,
            "filing_type": filing_type,
            "filing_id": filing_id,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "text": chunk,
            "char_count": len(chunk),
            "processed_at": datetime.now().isoformat()
        })

    return chunked_documents


# ============================================================
# STEP 5: Process all filings for a single company
# ============================================================
def process_company(company):
    """
    Processes all SEC filings for a given company
    Extracts text and splits into chunks
    """
    ticker = company["ticker"]
    name = company["name"]
    sector = company["sector"]

    print(f"\n📄 Processing filings for {name} ({ticker})...")

    company_dir = os.path.join(RAW_FILINGS_DIR, ticker)

    if not os.path.exists(company_dir):
        print(f"  ⚠️ No filings found for {ticker}")
        return []

    all_chunks = []

    # Loop through each filing type (10-K, 10-Q)
    for filing_type in ["10-K"]:
        filing_type_dir = os.path.join(company_dir, filing_type)

        if not os.path.exists(filing_type_dir):
            continue

        # Loop through each filing
        for filing_id in os.listdir(filing_type_dir):
            filing_dir = os.path.join(filing_type_dir, filing_id)

            if not os.path.isdir(filing_dir):
                continue

            # Find the main filing file
            filing_file = os.path.join(filing_dir, "full-submission.txt")

            if not os.path.exists(filing_file):
                continue

            print(f"  Processing {filing_type} filing: {filing_id}")

            # Extract clean text
            text = extract_text(filing_file)

            if not text or len(text) < 100:
                print(f"  ⚠️ Could not extract text from {filing_id}")
                continue

            print(f"  ✅ Extracted {len(text):,} characters")

            # Split into chunks
            chunks = chunk_text(text, ticker, filing_type, filing_id)

            # Add company metadata to each chunk
            for chunk in chunks:
                chunk["company_name"] = name
                chunk["sector"] = sector

            print(f"  ✅ Created {len(chunks)} chunks")

            all_chunks.extend(chunks)

    return all_chunks


# ============================================================
# STEP 6: Save chunks to JSON file
# ============================================================
def save_chunks(chunks, ticker):
    """
    Saves processed chunks to a JSON file
    One file per company for easy management
    """
    output_path = os.path.join(PROCESSED_DIR, f"{ticker}_chunks.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"  ✅ Saved {len(chunks)} chunks to {output_path}")


# ============================================================
# STEP 7: Main function
# ============================================================
def main():
    print("🚀 Starting document processing...")
    print(f"📊 Chunk size: {CHUNK_SIZE} characters")
    print(f"🔄 Chunk overlap: {CHUNK_OVERLAP} characters")

    # Create output directory
    create_directories()

    total_chunks = 0

    # Process each company
    for company in COMPANIES:
        chunks = process_company(company)

        if chunks:
            save_chunks(chunks, company["ticker"])
            total_chunks += len(chunks)

    print(f"\n🎉 Document processing complete!")
    print(f"📊 Total chunks created: {total_chunks:,}")
    print(f"📁 Chunks saved to: {PROCESSED_DIR}")


# ============================================================
# Run the script
# ============================================================
if __name__ == "__main__":
    main()