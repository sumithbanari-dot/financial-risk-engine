import streamlit as st
import yfinance as yf

from src.inference import predict_risk
from src.rag import retrieve_news
from src.llm import generate_answer


TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "JPM", "BAC", "JNJ",
    "PFE", "WMT", "COST", "KO", "XOM",
    "CVX", "SPY", "QQQ", "DIA", "^GSPC"
]


st.set_page_config(
    page_title="Financial Risk Engine",
    layout="wide"
)

st.title("Financial Risk Engine")

st.write(
    "ML-based financial risk prediction with "
    "RAG-powered financial research."
)

ticker = st.selectbox(
    "Select a ticker",
    TICKERS
)


st.subheader("Risk Prediction")


if st.button("Analyze Risk"):

    with st.spinner("Analyzing market risk..."):

        data = yf.download(
            ticker,
            start="2018-01-01",
            progress=False,
            auto_adjust=True
        )

        if data.empty:

            st.error(
                "Unable to download market data."
            )

        else:

            try:

                result = predict_risk(data)

                volatility = result[
                    "predicted_volatility"
                ]

                risk_probability = result[
                    "risk_probability"
                ]

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted 5-Day Volatility",
                        f"{volatility:.2%}"
                    )

                with col2:

                    st.metric(
                        "Extreme Downside Risk",
                        f"{risk_probability:.2%}"
                    )

            except Exception as error:

                st.error(
                    f"Risk analysis failed: {error}"
                )


st.subheader("Ask the Financial AI")


query = st.text_input(
    "Ask a question about the selected ticker",
    placeholder="Example: What recent developments could affect Apple?"
)


if st.button("Ask AI"):

    if not query.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Analyzing financial information..."
        ):

            try:

                data = yf.download(
                    ticker,
                    start="2018-01-01",
                    progress=False,
                    auto_adjust=True
                )

                if data.empty:

                    st.error(
                        "Unable to download market data."
                    )

                else:

                    risk_result = predict_risk(
                        data
                    )

                    news = retrieve_news(
                        ticker,
                        query
                    )

                    if not news:

                        st.warning(
                            "No recent financial information found."
                        )

                    else:

                        answer = generate_answer(
                            ticker,
                            query,
                            news,
                            risk_result
                        )

                        st.subheader(
                            "AI Response"
                        )

                        st.write(answer)

            except Exception as error:

                st.error(
                    f"AI analysis failed: {error}"
                )