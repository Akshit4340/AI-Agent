from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import numpy as np

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL=os.getenv("EMBEDDING_MODEL")
KB_FOLDER=os.getenv("KB_FOLDER")
VECTOR_STORE_PATH=os.getenv("VECTOR_STORE_PATH")


def load_doc(folder=KB_FOLDER):

    documents = []

    for filename in os.listdir(folder):

        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)

        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source":filename,
                    "text": f.read()
                }
            )


        f.close()

    return documents

def cosine_similarity(vec1, vec2):
    dot_prod = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_prod / (norm1 * norm2)

def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )

    return response.data[0].embedding

def add_embeddings(chunks):



    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector


    return chunks

def search(query, top_k=3):
    query_vector = get_embedding(query)

    results = []

    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score": float(score),
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"])

        })

    

    results.sort(key = lambda rec: rec["score"], reverse=True)

    return results[:top_k]

def chunk_doc(doc):
    chunks = []
    chunk_id = 0
    for part in doc["text"].split("\n\n"):
        part = part.strip()

        if part:
            chunks.append({
                "source": doc["source"],
                "chunk_id": chunk_id,
                "text": part
            })
            chunk_id += 1

    return chunks

def create_chunks():
    documents = load_doc()

    chunks = []

    for doc in documents:
        chunks.extend(chunk_doc(doc))

    return chunks

def save_vector_store(chunks):

    with open(VECTOR_STORE_PATH, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=4)

def load_vector_store():
    

    with open(VECTOR_STORE_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    return chunks


def load_chunks():
    if os.path.exists(VECTOR_STORE_PATH):
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} chunks from vector store")
    else:
        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)
        print(f"Created and saved {len(chunks)} chunks to vector store")

    return chunks

chunks = load_chunks()


# Limitations
'''
1. Small model qwen3:4b may skip the tool call
2. Wrong chunk may be picked
3. vector_store.json can become stale - if our KB changed
4. If we change our embed model, vector_json is no longer valid
5. we compare query embedding with every chunk which is slow if w have millions of chunks

'''