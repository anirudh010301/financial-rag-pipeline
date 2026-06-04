# ============================================================
# app.py
# Streamlit dashboard for our Financial RAG Pipeline
# Connects to our FastAPI backend to get answers
# ============================================================

import streamlit as st
import requests
import json
from datetime import datetime

# ============================================================
# STEP 1: Page configuration
# ============================================================
st.set_page_config(
    page_title="Financial Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# STEP 2: Custom CSS for professional look
# ============================================================
st.markdown("""
    <style>
    .stApp { background-color: #0a0a0a; color: #e0e0e0; }
    [data-testid="stSidebar"] { background-color: #111111; }
    .stTextInput input { background-color: #1a1a1a; color: #ffffff; }
    .stSelectbox select { background-color: #1a1a1a; color: #ffffff; }
    h1, h2, h3 { color: #ffffff !important; }
    .answer-box {
        background-color: #1a1a1a;
        border: 1px solid #2a2a2a;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0;
    }
    .source-tag {
        background-color: #2a2a2a;
        border-radius: 4px;
        padding: 4px 8px;
        margin: 2px;
        display: inline-block;
        font-size: 12px;
    }
    .metric-card {
        background-color: #1a1a1a;
        border: 1px solid #2a2a2a;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# STEP 3: API configuration
# ============================================================
import os
API_URL = os.getenv("API_URL", "http://localhost:8000")


# ============================================================
# STEP 4: Helper functions to call our FastAPI
# ============================================================
@st.cache_data(ttl=3600)
def get_companies():
    """Fetches list of companies from our API"""
    try:
        response = requests.get(f"{API_URL}/companies")
        return response.json()["companies"]
    except:
        return []

def ask_question(question, ticker=None):
    """Calls the Q&A endpoint"""
    payload = {"question": question}
    if ticker and ticker != "All Companies":
        payload["ticker"] = ticker
    response = requests.post(f"{API_URL}/question", json=payload)
    return response.json()

def get_summary(ticker, filing_type="10-K"):
    """Calls the summarization endpoint"""
    payload = {"ticker": ticker, "filing_type": filing_type}
    response = requests.post(f"{API_URL}/summarize", json=payload)
    return response.json()

def compare_two(ticker1, ticker2, topic):
    """Calls the comparison endpoint"""
    payload = {"ticker1": ticker1, "ticker2": ticker2, "topic": topic}
    response = requests.post(f"{API_URL}/compare", json=payload)
    return response.json()

def get_sentiment(ticker):
    """Calls the sentiment endpoint"""
    payload = {"ticker": ticker}
    response = requests.post(f"{API_URL}/sentiment", json=payload)
    return response.json()

# ============================================================
# STEP 5: Load companies
# ============================================================
companies = get_companies()
tickers = [c["ticker"] for c in companies]
company_names = {c["ticker"]: c["name"] for c in companies}

# ============================================================
# STEP 6: Sidebar
# ============================================================
st.sidebar.markdown("# 📊 Financial Intelligence")
st.sidebar.markdown("<p style='color:#888888; font-size:12px;'>Powered by SEC EDGAR + Llama 3</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Navigation
page = st.sidebar.radio(
    "Navigate",
    ["💬 Q&A Chat", "📄 Filing Summarizer", "🔍 Company Comparison", "📈 Sentiment Analysis"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("<p style='color:#888888; font-size:11px;'>Companies tracked:</p>", unsafe_allow_html=True)
for company in companies:
    st.sidebar.markdown(f"<p style='color:#888888; font-size:11px;'>• {company['name']} ({company['ticker']})</p>", unsafe_allow_html=True)

# ============================================================
# PAGE 1: Q&A Chat
# ============================================================
if page == "💬 Q&A Chat":
    st.title("💬 Financial Q&A")
    st.markdown("<p style='color:#888888;'>Ask any question about SEC filings from our 10 companies</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col1:
        question = st.text_input(
            "Your question",
            placeholder="e.g. What are Apple's main risk factors?"
        )

    with col2:
        ticker_options = ["All Companies"] + tickers
        selected_ticker = st.selectbox("Filter by company", ticker_options)

    # Example questions
    st.markdown("<p style='color:#888888; font-size:12px;'>Example questions:</p>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Apple's main risks"):
            question = "What are Apple's main risks?"
            selected_ticker = "AAPL"
    with col2:
        if st.button("NVIDIA's AI strategy"):
            question = "What is NVIDIA's AI strategy?"
            selected_ticker = "NVDA"
    with col3:
        if st.button("Tesla's challenges"):
            question = "What challenges does Tesla face?"
            selected_ticker = "TSLA"

    if st.button("🔍 Ask", type="primary") and question:
        with st.spinner("🤔 Llama 3 is thinking..."):
            ticker = selected_ticker if selected_ticker != "All Companies" else None
            result = ask_question(question, ticker)

        if result.get("status") == "success":
            st.markdown("### Answer")
            st.markdown(f"""<div class='answer-box'>{result['answer']}</div>""", unsafe_allow_html=True)

            st.markdown("### Sources")
            for source in result.get("sources", []):
                st.markdown(f"<span class='source-tag'>📄 {source}</span>", unsafe_allow_html=True)

            st.markdown(f"<p style='color:#888888; font-size:12px; margin-top:10px;'>Used {result['chunks_used']} relevant chunks</p>", unsafe_allow_html=True)
        else:
            st.error("Error getting answer. Make sure the API is running!")

# ============================================================
# PAGE 2: Filing Summarizer
# ============================================================
elif page == "📄 Filing Summarizer":
    st.title("📄 Filing Summarizer")
    st.markdown("<p style='color:#888888;'>Get instant AI-powered summaries of SEC filings</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        selected_ticker = st.selectbox("Select Company", tickers)
    with col2:
        filing_type = st.selectbox("Filing Type", ["10-K", "10-Q"])

    if st.button("📄 Generate Summary", type="primary"):
        with st.spinner(f"📄 Summarizing {selected_ticker} {filing_type}..."):
            result = get_summary(selected_ticker, filing_type)

        if result.get("status") == "success":
            st.markdown(f"### {company_names.get(selected_ticker, selected_ticker)} — {filing_type} Summary")
            st.markdown(f"""<div class='answer-box'>{result['summary']}</div>""", unsafe_allow_html=True)
            st.markdown(f"<p style='color:#888888; font-size:12px;'>Based on {result['chunks_used']} filing chunks</p>", unsafe_allow_html=True)
        else:
            st.error("Error generating summary. Make sure the API is running!")

# ============================================================
# PAGE 3: Company Comparison
# ============================================================
elif page == "🔍 Company Comparison":
    st.title("🔍 Company Comparison")
    st.markdown("<p style='color:#888888;'>Compare two companies side by side using their SEC filings</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        ticker1 = st.selectbox("First Company", tickers, index=0)
    with col2:
        ticker2 = st.selectbox("Second Company", tickers, index=2)

    topic = st.text_input(
        "Comparison Topic",
        placeholder="e.g. AI strategy, risk factors, revenue growth"
    )

    # Example topics
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("AI Strategy"):
            topic = "artificial intelligence strategy"
    with col2:
        if st.button("Risk Factors"):
            topic = "main risk factors and challenges"
    with col3:
        if st.button("Growth Strategy"):
            topic = "growth strategy and future plans"

    if st.button("🔍 Compare", type="primary") and topic:
        with st.spinner(f"🔍 Comparing {ticker1} vs {ticker2}..."):
            result = compare_two(ticker1, ticker2, topic)

        if result.get("status") == "success":
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"### {result['company1']}")
            with col2:
                st.markdown(f"### {result['company2']}")

            st.markdown("### Comparison Analysis")
            st.markdown(f"""<div class='answer-box'>{result['comparison']}</div>""", unsafe_allow_html=True)
        else:
            st.error("Error comparing companies. Make sure the API is running!")

# ============================================================
# PAGE 4: Sentiment Analysis
# ============================================================
elif page == "📈 Sentiment Analysis":
    st.title("📈 Sentiment Analysis")
    st.markdown("<p style='color:#888888;'>Analyze the tone and sentiment of SEC filings</p>", unsafe_allow_html=True)
    st.markdown("---")

    selected_ticker = st.selectbox("Select Company", tickers)

    if st.button("📈 Analyze Sentiment", type="primary"):
        with st.spinner(f"📈 Analyzing {selected_ticker} sentiment..."):
            result = get_sentiment(selected_ticker)

        if result.get("status") == "success":
            col1, col2, col3 = st.columns(3)

            with col1:
                sentiment = result["overall_sentiment"]
                emoji = "📈" if sentiment == "positive" else "📉" if sentiment == "negative" else "➡️"
                st.markdown(f"""<div class='metric-card'>
                    <h2>{emoji}</h2>
                    <h3>{sentiment.upper()}</h3>
                    <p style='color:#888888;'>Overall Sentiment</p>
                </div>""", unsafe_allow_html=True)

            with col2:
                score = result["average_score"]
                color = "#00ff88" if score > 0 else "#ff4444" if score < 0 else "#888888"
                st.markdown(f"""<div class='metric-card'>
                    <h2 style='color:{color};'>{score}</h2>
                    <p style='color:#888888;'>Sentiment Score (-1 to 1)</p>
                </div>""", unsafe_allow_html=True)

            with col3:
                counts = result["sentiment_counts"]
                st.markdown(f"""<div class='metric-card'>
                    <p>📈 Positive: {counts['positive']}</p>
                    <p>📉 Negative: {counts['negative']}</p>
                    <p>➡️ Neutral: {counts['neutral']}</p>
                    <p style='color:#888888;'>Chunk Breakdown</p>
                </div>""", unsafe_allow_html=True)

            st.markdown(f"<p style='color:#888888; font-size:12px; margin-top:10px;'>Company: {result['company_name']}</p>", unsafe_allow_html=True)
        else:
            st.error("Error analyzing sentiment. Make sure the API is running!")
