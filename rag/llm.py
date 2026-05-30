# ============================================================
# llm.py
# This script handles all communication with our local
# Llama 3 model running through Ollama
# ============================================================

import requests
import json
from dotenv import load_dotenv
import os

# ============================================================
# STEP 1: Load environment variables
# ============================================================
load_dotenv()

# ============================================================
# STEP 2: Configuration
# ============================================================

# Ollama runs locally on port 11434 by default
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# The model we want to use
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# ============================================================
# STEP 3: Function to call Ollama API
# ============================================================
def call_llm(prompt, system_prompt=None, temperature=0.1):
    """
    Sends a prompt to our local Llama 3 model via Ollama API
    and returns the response.

    temperature controls creativity:
    - 0.0 = very focused and deterministic (good for facts)
    - 1.0 = very creative and random
    - We use 0.1 for financial analysis — we want accuracy
    """

    # Build the messages list
    messages = []

    # Add system prompt if provided
    # System prompt tells the LLM how to behave
    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    # Add the user's question
    messages.append({
        "role": "user",
        "content": prompt
    })

    # Call the Ollama API
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,          # Get full response at once
            "options": {
                "temperature": temperature
            }
        },
        timeout=120                   # Wait up to 2 minutes for response
    )

    # Check if the request was successful
    response.raise_for_status()

    # Extract and return the response text
    return response.json()["message"]["content"]


# ============================================================
# STEP 4: Test the LLM connection
# ============================================================
def test_llm():
    """Tests the connection to our local Llama 3 model"""

    print("🧪 Testing Llama 3 connection...")

    system_prompt = """You are a financial analyst assistant. 
    Answer questions about SEC filings and financial documents clearly and concisely."""

    question = "What is a 10-K filing and why is it important for investors?"

    print(f"Question: {question}")
    print("Thinking...")

    response = call_llm(question, system_prompt=system_prompt)

    print(f"\nResponse:\n{response}")
    print("\n✅ Llama 3 is working correctly!")


# ============================================================
# Run the test
# ============================================================
if __name__ == "__main__":
    test_llm()