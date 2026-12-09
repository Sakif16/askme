import requests
import numpy as np
import pathlib as Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(texts):
    req = requests.post(f'{OLLAMA}/api/embed', json = {"model": EMBED_MODEL, "input": texts})
    return np.array(req.json()["embeddings"])

def ask_llm(prompt):
    req = requests.post(f'{OLLAMA}/api/chat', json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    return req.json()["message"]["content"]