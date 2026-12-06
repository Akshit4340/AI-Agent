from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL=os.getenv("EMBEDDING_MODEL")
KB_FOLDER=os.getenv("KB_FOLDER")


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


def add_embeddings(documents):


    for doc in documents:
        vector = get_embedding(doc["text"])
        doc["vector"] = vector


    return documents


def search(query, documents, top_k=3):
    query_vector = get_embedding(query)

    results = []

    for doc in documents:
        score = cosine_similarity(query_vector, doc["vector"])
        results.append({
            "score": float(score),
            "source": doc["source"],
            "text": doc["text"],
            "size": len(doc["text"])

        })

    

    results.sort(key = lambda rec: rec["score"], reverse=True)

    return results[:top_k]


def test(user_query, documents, top_k=3):

    print(f"Searching for: {user_query}")

    results = search(user_query, documents, top_k=top_k)

    for r in results:
        print(f"Score: {r['score']:.2f}, Source: {r['source']}, Size: {r['size']}")



documents = load_doc()
print(documents[0])
documents = add_embeddings(documents)

print(f"Loaded {len(documents)} documents from {KB_FOLDER}")

user_quer = "How many days I will get for my sick leave?"
test(user_quer, documents, top_k=3)