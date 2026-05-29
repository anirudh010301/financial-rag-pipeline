# ============================================================
# sec_downloader.py
# This script downloads SEC filings (10-K and 10-Q) from
# the SEC EDGAR database for our 10 target companies
# ============================================================

import os
import json
import requests
import time
from datetime import datetime
from dotenv import load_dotenv
from sec_edgar_downloader import Downloader

# ============================================================
# STEP 1: Load environment variables
# ============================================================
load_dotenv()

# ============================================================
# STEP 2: Configuration
# ============================================================

# Your name and email for SEC EDGAR API identification
# SEC requires this to identify who is making requests
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT")

# Directory where we'll save downloaded filings
RAW_FILINGS_DIR = "ingestion/raw_filings"

# ============================================================
# STEP 3: Define our 10 target companies
# Each entry has ticker, company name and sector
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

# Filing types we want to download
FILING_TYPES = ["10-K", "10-Q"]

# How many of each filing type to download per company
# 1 annual report + 4 quarterly reports = good coverage
FILING_COUNTS = {
    "10-K": 1,   # Last 1 annual report
    "10-Q": 4    # Last 4 quarterly reports
}

# ============================================================
# STEP 4: Create the raw filings directory if it doesn't exist
# ============================================================
def create_directories():
    """Creates the directory structure for storing raw filings"""
    os.makedirs(RAW_FILINGS_DIR, exist_ok=True)
    print(f"✅ Directory created: {RAW_FILINGS_DIR}")


# ============================================================
# STEP 5: Download filings for a single company
# ============================================================
def download_company_filings(ticker, company_name):
    """
    Downloads SEC filings for a given company ticker
    Uses the sec-edgar-downloader library to handle
    all the complex SEC API interactions
    """
    print(f"\n📥 Downloading filings for {company_name} ({ticker})...")

    # Initialize the downloader with our user agent
    # The download_folder tells it where to save files
    dl = Downloader(
        company_name="financial-rag-pipeline",
        email_address=SEC_USER_AGENT.split(" ")[-1] if SEC_USER_AGENT else "user@email.com",
        download_folder=RAW_FILINGS_DIR
    )

    # Download each filing type
    for filing_type in FILING_TYPES:
        try:
            count = FILING_COUNTS[filing_type]
            print(f"  Downloading {count} {filing_type} filing(s)...")

            dl.get(
                filing_type,    # Type of filing (10-K or 10-Q)
                ticker,         # Company ticker symbol
                limit=count     # How many to download
            )

            print(f"  ✅ {filing_type} downloaded successfully!")

            # Wait 1 second between requests to be polite to SEC servers
            # SEC has rate limits — being too fast can get you blocked
            time.sleep(1)

        except Exception as e:
            print(f"  ⚠️ Could not download {filing_type} for {ticker}: {e}")

    print(f"✅ Finished downloading filings for {company_name}")


# ============================================================
# STEP 6: Save a metadata file tracking what we downloaded
# ============================================================
def save_metadata():
    """
    Saves a JSON file with metadata about our downloads
    This helps us track what's been downloaded and when
    This is important for incremental processing later
    """
    metadata = {
        "last_updated": datetime.now().isoformat(),
        "companies": COMPANIES,
        "filing_types": FILING_TYPES,
        "filing_counts": FILING_COUNTS
    }

    metadata_path = os.path.join(RAW_FILINGS_DIR, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✅ Metadata saved to {metadata_path}")


# ============================================================
# STEP 7: Main function
# ============================================================
def main():
    print("🚀 Starting SEC EDGAR filing download...")
    print(f"📊 Companies: {len(COMPANIES)}")
    print(f"📄 Filing types: {FILING_TYPES}")

    # Create directories
    create_directories()

    # Download filings for each company
    for company in COMPANIES:
        download_company_filings(
            ticker=company["ticker"],
            company_name=company["name"]
        )

        # Wait 2 seconds between companies to respect SEC rate limits
        time.sleep(2)

    # Save metadata
    save_metadata()

    print("\n🎉 All filings downloaded successfully!")
    print(f"📁 Files saved to: {RAW_FILINGS_DIR}")


# ============================================================
# Run the script
# ============================================================
if __name__ == "__main__":
    main()