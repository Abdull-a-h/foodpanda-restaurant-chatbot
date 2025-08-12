# 🍔 Restaurant Guru - AI-Powered Chatbot

Restaurant Guru is a sophisticated, full-stack chatbot application that provides personalized restaurant recommendations. It leverages a Retrieval-Augmented Generation (RAG) architecture powered by Groq's fast inference engine, Pinecone's vector database for semantic search, and a Streamlit-based user interface.

The project demonstrates a complete end-to-end data pipeline, from manual-assisted data scraping and cleaning to building a conversational AI with long-term memory.

## ✨ Features

- **Conversational AI:** Engage in natural, multi-turn conversations. The chatbot remembers the context of your last 7 exchanges.
- **RAG Architecture:** Combines the power of a Large Language Model (Groq Llama3) with a specialized knowledge base of restaurant data.
- **Semantic Search:** Uses Pinecone and sentence-transformer embeddings to understand the *meaning* behind your queries, not just keywords. Find "pasta" by searching for Italian restaurants, or "value for money" by finding places with good deals.
- **Rich Data:** The knowledge base includes details like ratings, cuisine types, top menu items, reviews, and available deals.
- **Manual-Assisted Data Pipeline:** A robust, two-phase data collection process to bypass sophisticated anti-bot measures and gather high-quality, real-world data.
- **FastAPI Backend:** A scalable and modern asynchronous backend to serve the RAG system.
- **Streamlit Frontend:** A clean, interactive, and easy-to-use chat interface.

## 🛠️ Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **AI/ML:** Groq (Llama3), Pinecone, Sentence-Transformers, Pandas
- **Frontend:** Streamlit
- **Data Scraping:** BeautifulSoup, Requests

## 🚀 Getting Started

Follow these instructions to set up and run the project locally.

### 1. Prerequisites

- Python 3.9+
- Git

### 2. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/restaurant-chatbot.git
cd restaurant-chatbot