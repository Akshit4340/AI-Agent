import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[{"role": "user", "content": "Explain what is GenAI in 100 words. Don't give words number at last of your response."}],
    stream=True
)

full_response = ""

for chunk in stream:

    if not chunk.choices:
        continue

    piece = chunk.choices[0].delta.content
    if piece:
        full_response += piece
        print(piece, end="", flush=True)


print("\n\nFull response received:")
print("\n" + full_response) #Will send to LLM for history and context for next response.