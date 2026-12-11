# Financial Risk Engine

An end-to-end financial risk analysis system that combines machine learning, financial news retrieval, semantic search, and generative AI to provide data-driven risk insights for multiple financial assets.

The system predicts **future 5-day volatility** and **extreme downside-risk probability** using historical market data. It then retrieves relevant financial news using **Hugging Face embeddings and ChromaDB** and uses **Google Gemini** to generate a concise explanation of the predicted risk.

> **Note:** This project is intended for educational and research purposes only and does not provide financial or investment advice.

---

## Overview

Financial markets are affected by both historical price behavior and current market events.

This project combines these two sources of information:

1. **Machine Learning**
   - Learns patterns from historical market data.
   - Predicts future volatility.
   - Estimates the probability of an extreme downside event.

2. **Retrieval-Augmented Generation (RAG)**
   - Retrieves recent financial news for the selected ticker.
   - Converts news into vector embeddings using a Hugging Face Sentence Transformer.
   - Uses ChromaDB for semantic similarity search.

3. **Generative AI**
   - Sends the ML predictions and retrieved news to Google Gemini.
   - Produces a human-readable explanation of the current risk.

The application is deployed through a **Streamlit dashboard**.

---

## Key Features

- Multi-ticker financial risk analysis
- Historical market data collection using yFinance
- Market feature engineering
- Future 5-day volatility prediction
- Extreme downside-risk prediction
- Random Forest regression
- Random Forest classification
- Chronological train/validation/test splitting
- Hugging Face sentence embeddings
- ChromaDB vector database
- Semantic financial-news retrieval
- Gemini-powered risk explanation
- Streamlit interactive dashboard
- Offline model training with fast inference

---

## System Architecture

```text
                         USER
                           |
                           v
                  +----------------+
                  |   Streamlit    |
                  |   Dashboard    |
                  +-------+--------+
                          |
                          v
                  +----------------+
                  | Ticker Selection|
                  +-------+--------+
                          |
              +-----------+-----------+
              |                       |
              v                       v
      +---------------+       +---------------+
      |  Market Data  |       | Financial News|
      |    yFinance   |       |   RSS Feed    |
      +-------+-------+       +-------+-------+
              |                       |
              v                       v
      +---------------+       +---------------+
      |    Feature    |       |   Hugging     |
      |  Engineering  |       |    Face       |
      +-------+-------+       |  Embeddings   |
              |               +-------+-------+
              |                       |
              v                       v
      +---------------+       +---------------+
      | Random Forest |       |   ChromaDB    |
      |   Models      |       | Semantic Search|
      +-------+-------+       +-------+-------+
              |                       |
              +-----------+-----------+
                          |
                          v
                  +----------------+
                  | Google Gemini  |
                  |   Explanation  |
                  +-------+--------+
                          |
                          v
                  +----------------+
                  | Risk Analysis  |
                  |    Output      |
                  +----------------+