from langchain_community.vectorstores import Qdrant
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from dotenv import load_dotenv

import os

load_dotenv()

qdrant_api_key = os.getenv("QDRANT_API_KEY")
qdrant_url = os.getenv("QDRANT_URL")
openai_api_key = os.getenv("OPENAI_API_KEY")
collection_name = "Websites"

if not qdrant_api_key or not qdrant_url:
    raise RuntimeError("QDRANT_API_KEY and QDRANT_URL must be set in the environment or .env file.")
if not openai_api_key:
    raise RuntimeError("OPENAI_API_KEY must be set in the environment or .env file.")

client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key
)

vector_store = Qdrant(
    client=client,
    collection_name=collection_name,
    embeddings=OpenAIEmbeddings(
        api_key=openai_api_key
    )
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=20,
    length_function=len
)


def create_collection(collection_name):
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=1536, distance=models.Distance.COSINE)
        )
        print(f"Collection {collection_name} created successfully")
    except UnexpectedResponse as exc:
        if "already exists" in str(exc):
            print(f"Collection {collection_name} already exists")
        else:
            raise


def upload_website_to_collection(url: str):
    loader = WebBaseLoader(url)
    docs = loader.load_and_split(text_splitter)
    for doc in docs:
        doc.metadata = {"source_url": url}

    vector_store.add_documents(docs)
    print(
        f"successfully uploaded {len(docs)} documents to collection {collection_name}")


create_collection(collection_name)
upload_website_to_collection('https://hamel.dev/blog/posts/evals/')