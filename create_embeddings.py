import json
import os

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


INPUT_FILE = "data/documents/medical_chunks.jsonl"
OUTPUT_DIR = "data/vectorstore"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading medical chunks...")

documents = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            documents.append(json.loads(line))

print(f"Loaded {len(documents)} chunks")


print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [doc["text"] for doc in documents]

print("Generating embeddings...")

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.asarray(embeddings, dtype="float32")

print(f"Embedding shape: {embeddings.shape}")


print("Creating FAISS index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print(f"FAISS index contains {index.ntotal} vectors")


index_path = os.path.join(OUTPUT_DIR, "medical.index")
documents_path = os.path.join(OUTPUT_DIR, "documents.json")

faiss.write_index(index, index_path)

with open(documents_path, "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)

print("\nEMBEDDINGS COMPLETE")
print(f"FAISS index saved to: {index_path}")
print(f"Documents saved to: {documents_path}")