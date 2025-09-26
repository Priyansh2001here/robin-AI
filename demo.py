from dotenv import load_dotenv

load_dotenv()

import streamlit as st
import os
import uuid
import numpy as np



from connection import QdrantDBClient
from kvcache import SQLiteKVStore
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
QDRANT_URL=        value=os.getenv("QDRANT_URL", "")
QDRANT_API_KEY=os.getenv("QDRANT_KEY", "")
COLLECTION_NAME=os.getenv("COLLECTION_NAME", "")


class E5HuggingFaceEmbeddings(HuggingFaceEmbeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prefixed_texts = [f"passage: {text}" for text in texts]
        return super().embed_documents(prefixed_texts)

def _cosine_similarity(vec1, vec2):
    """Calculates cosine similarity between two vectors."""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

PROMPT_TEMPLATE = """
You are a helpful assistant who is an expert in scientific papers.
Use the following pieces of context to answer the user's question.
The context includes text chunks and the full content of relevant tables from the paper.
If you don't know the answer from the context provided, just say that you don't know.

CONTEXT:
---
{context}
---

QUESTION: {question}

ANSWER:
"""

@st.cache_resource
def get_embedding_model():
    EMBEDDINGS_MODEL_ID = "intfloat/e5-small-v2"
    return E5HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_ID)

@st.cache_resource
def get_qdrant_client(url, api_key, embeddings_model):
    return QdrantDBClient(url=url, api_key=api_key, embedding_model=embeddings_model)


def get_sqlite_cache():
    return SQLiteKVStore()

@st.cache_resource
def get_llm(_api_key):
    os.environ["GOOGLE_API_KEY"] = _api_key
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.75,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )


def get_rag_response(query: str, collection_name: str, qdrant_client, hfembd, cache_store, llm):
    
    query_vec = hfembd.embed_query(f"query: {query}")

    search_results = qdrant_client.client.query_points(
        collection_name=collection_name,
        query=query_vec,
        limit=5,
        with_payload=True
    )

    initial_context_chunks = []
    candidate_table_ids = set()
    relevant_table_ids = set()

    for point in search_results.points:
        payload = point.payload
        initial_context_chunks.append(payload.get('text', ''))
        
        if payload.get('element_type') == 'caption':
            table_id = payload.get('describes_table_id')
            if table_id:
                relevant_table_ids.add(uuid.UUID(table_id).hex)
        
        if payload.get('refers_to_tables'):
            temp = [uuid.UUID(rtid).hex for rtid in payload['refers_to_tables']]
            candidate_table_ids.update(temp)
    
    similarity_threshold = 0.7
    for table_id in candidate_table_ids:
        if table_id in relevant_table_ids:
            continue

        table_data = cache_store.get_table(table_id)
        if not table_data or not table_data.get('caption'):
            continue
        
        caption = table_data['caption']
        caption_vector = hfembd.embed_query(f"passage: {caption}")
        similarity = _cosine_similarity(query_vec, caption_vector)
        
        if similarity >= similarity_threshold:
            relevant_table_ids.add(table_id)
            
    final_context = "\n\n".join(initial_context_chunks)
    if relevant_table_ids:
        final_context += "\n\n--- RELEVANT TABLES ---\n"
        for table_id in relevant_table_ids:
            table_data = cache_store.get_table(table_id)
            if table_data:
                final_context += f"\n--- Table (ID: {table_id}) ---\n"
                final_context += f"Caption: {table_data.get('caption', 'N/A')}\n"
                final_context += f"Content:\n{table_data.get('content', 'N/A')}\n"

    final_prompt = PROMPT_TEMPLATE.format(context=final_context, question=query)
    # response = llm.invoke(final_prompt)
    
    return "final_prompt", final_context


st.set_page_config(page_title="Scientific Paper RAG Chatbot", layout="wide")
st.title("🔬 Scientific Paper RAG Chatbot")
st.write("This chatbot uses a Retrieval-Augmented Generation (RAG) system to answer questions about scientific papers based on a vector database.")


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about the paper..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking... Retrieving context and generating answer..."):
            try:
                # Load resources using cached functions
                hfembd = get_embedding_model()
                qdrant_client = get_qdrant_client(QDRANT_URL, QDRANT_API_KEY, hfembd)
                cache_store = get_sqlite_cache()
                llm = get_llm(GEMINI_API_KEY)
                
                # Get response from the RAG pipeline
                response, context = get_rag_response(                    query=prompt, 
                    collection_name=COLLECTION_NAME,
                    qdrant_client=qdrant_client, 
                    hfembd=hfembd, 
                    cache_store=cache_store, 
                    llm=llm)
                
                with st.expander("View Retrieved Context"):
                    st.text(context)
                st.markdown(response)
                
            except Exception as e:
                error_message = f"An error occurred: {e}"
                st.error(error_message)
                response = error_message

    st.session_state.messages.append({"role": "assistant", "content": response})