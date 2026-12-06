import os

from openai import OpenAI
from dotenv import load_dotenv
import numpy as np


load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

def get_embedding(text):
    response = client.embeddings.create(
        model = os.getenv("EMBEDDING_MODEL"),
        input = text
    )
    return response.data[0].embedding

def cosine_similarity(vec1, vec2):
    dot_prod = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_prod / (norm1 * norm2)

text1 = "Hello world"
text2 = "Hello everyone"
text3 = "Rust is a systems programming language."

embedding1 = get_embedding(text1)
embedding2 = get_embedding(text2)
embedding3 = get_embedding(text3)

similarity1_2 = cosine_similarity(embedding1, embedding2)
similarity1_3 = cosine_similarity(embedding1, embedding3)
similarity2_3 = cosine_similarity(embedding2, embedding3)


print(f"Similarity between '{text1}' and '{text2}': {similarity1_2:.2f}")
print(f"Similarity between '{text1}' and '{text3}': {similarity1_3:.2f}")
print(f"Similarity between '{text2}' and '{text3}': {similarity2_3:.2f}")