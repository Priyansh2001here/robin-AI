import pickle
import json
import os 
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

from connection import QdrantDBClient
from pdf_parser import PDFParser

from dotenv import load_dotenv

load_dotenv()


EMBEDDINGS_MODEL_ID = "intfloat/e5-small-v2"
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)
CHUNKS_CACHE_PATH = os.path.join(CACHE_DIR, "chunks_cache.pkl")
TABLE_STORE_CACHE_PATH = os.path.join(CACHE_DIR, "table_store_cache.pkl")
PDF_FILE_PATH = "./ppr_vilt.pdf"


class E5HuggingFaceEmbeddings(HuggingFaceEmbeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Add the "passage: " prefix to each document
        prefixed_texts = [f"passage: {text}" for text in texts]
        return super().embed_documents(prefixed_texts)

hfembd =  E5HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_ID,)
semantic_chunker = SemanticChunker(hfembd)

def main():
    qdrant_url=os.getenv("QDRANT_URL")
    qdrant_api_key=os.getenv("QDRANT_KEY")
    COLLECTION_NAME = os.getenv("COLLECTION_NAME")

    if os.path.exists(CHUNKS_CACHE_PATH) and os.path.exists(TABLE_STORE_CACHE_PATH):
            print("Loading chunks and table store from cache...")
            with open(CHUNKS_CACHE_PATH, 'rb') as f:
                chunks = pickle.load(f)
            with open(TABLE_STORE_CACHE_PATH, 'rb') as f:
                table_store = pickle.load(f)
    else:
        print("No cache found. Parsing PDF and creating chunks...")
        parser = PDFParser(PDF_FILE_PATH, semantic_chunker)
        chunks, table_store = parser.create_chunks()

        print("Saving chunks and table store to cache...")
        with open(CHUNKS_CACHE_PATH, 'wb') as f:
            pickle.dump(chunks, f)
        with open(TABLE_STORE_CACHE_PATH, 'wb') as f:
            pickle.dump(table_store, f)

        if not chunks:
            print("No chunks were created. Exiting.")
            return

    qdrant_db_client = QdrantDBClient(
        url=qdrant_url,
        api_key=qdrant_api_key,
        embedding_model=hfembd
    )
    
    # 5. Create collection and upload the points
    qdrant_db_client.create_collection(collection_name=COLLECTION_NAME)
    qdrant_db_client.upload_chunks(collection_name=COLLECTION_NAME, chunks=chunks)
    

if __name__ == "__main__":
    main()
