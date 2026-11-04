import json
import os

print("=" * 60)
print("CHUNKING MEDICAL DOCUMENTS")
print("=" * 60)

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

input_path = "data/documents/medical_documents.jsonl"
output_path = "data/documents/medical_chunks.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# ---------------------------------------------------------
# Load documents
# ---------------------------------------------------------

documents = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        documents.append(json.loads(line))

print("\nDocuments loaded:", len(documents))


# ---------------------------------------------------------
# Create chunks
# ---------------------------------------------------------

chunks = []

for document in documents:

    text = document["text"]

    start = 0
    chunk_number = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk_text = text[start:end].strip()

        if chunk_text:

            chunk = {
                "chunk_id": len(chunks),
                "document_id": document["id"],
                "chunk_number": chunk_number,
                "text": chunk_text,
                "question": document["question"],
                "category": document["category"],
                "question_type": document["question_type"],
                "question_focus": document["question_focus"],
                "document_source": document["document_source"],
                "document_url": document["document_url"]
            }

            chunks.append(chunk)

        chunk_number += 1

        # Move forward while keeping overlap
        start += CHUNK_SIZE - CHUNK_OVERLAP


# ---------------------------------------------------------
# Save chunks
# ---------------------------------------------------------

os.makedirs("data/documents", exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:

    for chunk in chunks:
        f.write(
            json.dumps(chunk, ensure_ascii=False) + "\n"
        )


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

print("\nChunks created:", len(chunks))

print("\nExample chunk:")
print("-" * 60)
print(chunks[0]["text"])
print("-" * 60)

print("\nChunk metadata:")
print("Chunk ID:", chunks[0]["chunk_id"])
print("Document ID:", chunks[0]["document_id"])
print("Category:", chunks[0]["category"])

print("\nChunks saved successfully!")
print("File:", output_path)

print("\n" + "=" * 60)
print("CHUNKING COMPLETE")
print("=" * 60)