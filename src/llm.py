import os
import time

import streamlit as st
from dotenv import load_dotenv
from google import genai


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    API_KEY = st.secrets.get("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is not set.")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.6-flash"


def generate_answer(ticker, query, news, risk_result):

    volatility = risk_result["predicted_volatility"]
    risk_probability = risk_result["risk_probability"]

    context = "\n\n".join(news)

    prompt = f"""
You are a financial research assistant.

Ticker: {ticker}

ML Risk:
5-Day Volatility: {volatility:.2%}
Extreme Downside Risk: {risk_probability:.2%}

Current News:
{context}

Question:
{query}

Answer using both the ML results and retrieved news.

Explain:
- What the recent news says.
- What the ML risk results indicate.
- How the news is relevant to the risk assessment, if supported.

Keep facts from news separate from ML predictions.
Do not claim that the news caused the ML prediction.
Do not invent information missing from the retrieved news.
Do not predict stock prices or give investment advice.

Give a concise answer with:
1. Direct Answer
2. News Context
3. ML Risk
4. Overall Assessment
"""

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            return response.text

        except Exception as error:

            error_text = str(error)

            temporary_error = (
                "503" in error_text
                or "UNAVAILABLE" in error_text
                or "429" in error_text
                or "RESOURCE_EXHAUSTED" in error_text
            )

            if not temporary_error:
                raise error

            if attempt == 2:
                raise RuntimeError(
                    "Gemini is temporarily unavailable. "
                    "Please try again."
                )

            time.sleep(2 ** attempt)