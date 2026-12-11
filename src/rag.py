import re

import chromadb
import feedparser
import trafilatura
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.Client()

collection = client.get_or_create_collection(
    name="financial_news"
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fetch_article(url):

    try:

        downloaded = trafilatura.fetch_url(
            url,
            no_ssl=True
        )

        if not downloaded:
            return None

        return trafilatura.extract(downloaded)

    except Exception:
        return None


def load_news(ticker):

    url = (
        "https://news.google.com/rss/search?"
        f"q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
    )

    feed = feedparser.parse(url)

    articles = []
    seen = set()

    for article in feed.entries[:15]:

        title = clean_text(
            article.get("title", "")
        )

        if not title:
            continue

        key = title.lower()

        if key in seen:
            continue

        seen.add(key)

        article_url = article.get(
            "link",
            ""
        )

        article_text = None

        if article_url:
            article_text = fetch_article(
                article_url
            )

        if article_text and len(article_text) > 200:

            text = (
                "[Current News]\n"
                f"Title: {title}\n"
                f"Article: {article_text}"
            )

        else:

            text = (
                "[Current News]\n"
                f"Headline: {title}"
            )

        chunks = text_splitter.create_documents(
            [text]
        )

        for chunk in chunks:
            articles.append(
                chunk.page_content
            )

    return articles[:30]


def retrieve_news(ticker, query):

    documents = load_news(ticker)

    if not documents:
        return []

    embeddings = embedding_model.encode(
        documents
    ).tolist()

    ids = [
        f"{ticker}_{i}"
        for i in range(len(documents))
    ]

    collection.delete(
        where={
            "ticker": ticker
        }
    )

    collection.upsert(
        documents=documents,
        embeddings=embeddings,
        ids=ids,
        metadatas=[
            {
                "ticker": ticker
            }
            for _ in documents
        ]
    )

    query_embedding = embedding_model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(
            5,
            len(documents)
        ),
        where={
            "ticker": ticker
        }
    )

    return results["documents"][0]