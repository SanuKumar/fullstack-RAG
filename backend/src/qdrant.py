import os
import logging
from dotenv import load_dotenv

from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader

from qdrant_client import QdrantClient, models

# -------------------- Setup --------------------

load_dotenv()

logging.basicConfig(level=logging.INFO)

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

COLLECTION_NAME = "websites"

if not QDRANT_API_KEY or not QDRANT_URL:
    raise RuntimeError("QDRANT_API_KEY and QDRANT_URL must be set.")

# -------------------- Qdrant Client --------------------

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

# -------------------- Embeddings --------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------- Text Splitter --------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

# -------------------- Create Collection --------------------

def create_collection(collection_name: str):
    if client.collection_exists(collection_name):
        logging.info(f"Collection '{collection_name}' already exists")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )

    logging.info(f"Collection '{collection_name}' created successfully")

# -------------------- Vector Store (lazy init) --------------------

def get_vector_store() -> QdrantVectorStore:
    """Initialize vector store only after collection is guaranteed to exist."""
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )

# -------------------- Ingest Website --------------------

def upload_website(url: str):
    try:
        logging.info(f"Loading website: {url}")

        loader = WebBaseLoader(
            web_paths=(url,),
            requests_kwargs={
                "headers": {"User-Agent": "Mozilla/5.0"}
            }
        )

        docs = loader.load()
        split_docs = text_splitter.split_documents(docs)

        for doc in split_docs:
            doc.metadata["source_url"] = url

        vector_store = get_vector_store()
        vector_store.add_documents(split_docs, batch_size=64)

        logging.info(f"Uploaded {len(split_docs)} chunks from {url}")

    except Exception as e:
        logging.error(f"Error processing {url}: {e}")

# -------------------- Query (Retrieval) --------------------

def query_data(query: str):
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    results = retriever.invoke(query)  # replaces deprecated get_relevant_documents()

    print("\n🔍 Query:", query)
    print("=" * 50)

    for i, doc in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(doc.page_content[:300])
        print("Source:", doc.metadata.get("source_url"))

# -------------------- Main --------------------

if __name__ == "__main__":
    create_collection(COLLECTION_NAME)  # ensures collection exists first

    upload_website("https://hamel.dev/blog/posts/evals/")

    query_data("What are LLM evals?")