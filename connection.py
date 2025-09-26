# from qdrant_client import QdrantClient
# import os 

# qdrant_client = QdrantClient(
# )

# print(qdrant_client.get_collections())

from qdrant_client import QdrantClient, models
from langchain_core.embeddings import Embeddings
from typing import List, Dict, Any

class QdrantDBClient:
    def __init__(self, url: str, api_key: str, embedding_model: Embeddings):
        self.client = QdrantClient(url=url, api_key=api_key)
        self.embedding_model = embedding_model
        self.vector_size = self.embedding_model._client.get_sentence_embedding_dimension()

    def collection_exists(self, collection_name: str) -> bool:
        collections_response = self.client.get_collections()
        return any(collection.name == collection_name for collection in collections_response.collections)


    def create_collection(self, collection_name: str):

        if self.collection_exists(collection_name):
            return
        
        self.client.recreate_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE
            ),
            on_disk_payload=True
        )

    def upload_chunks(self, collection_name: str, chunks: List[Dict[str, Any]]):
        texts_to_embed = [chunk['text'] for chunk in chunks]
        
        print(f"Embedding {len(texts_to_embed)} text chunks")
        vectors = self.embedding_model.embed_documents(texts_to_embed) # batching
        # for i, chunk in enumerate(chunks):
        #     print(chunk)


        print("Uploading embeddings to Qdrant")
        print(chunks[:10])
        self.client.upload_points(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=chunk["id"].hex,
                    vector=vectors[i],
                    payload={**chunk["metadata"], "text": chunk["text"]}
                )
                for i, chunk in enumerate(chunks)
            ],
            wait=True,
        )
        print(f"uploaded {len(chunks)} points to '{collection_name}'")

