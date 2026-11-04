import pandas as pd
import json
import os

print("=" * 60)
print("PREPARING DOCUMENTS FOR RAG")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load cleaned dataset
# ---------------------------------------------------------

input_path = "data/medquad_clean.csv"

df = pd.read_csv(input_path)

print("\nCleaned dataset loaded.")
print("Number of records:", len(df))


# ---------------------------------------------------------
# 2. Create documents directory
# ---------------------------------------------------------

os.makedirs("data/documents", exist_ok=True)


# ---------------------------------------------------------
# 3. Create JSONL file
# ---------------------------------------------------------

output_path = "data/documents/medical_documents.jsonl"


documents = []

for index, row in df.iterrows():

    question = str(row["question"]).strip()
    answer = str(row["answer"]).strip()

    # Combine question and answer
    text = (
        f"Question: {question}\n\n"
        f"Answer: {answer}"
    )

    # Metadata
    document = {
        "id": index,
        "text": text,
        "question": question,
        "answer": answer,
        "category": str(row["category"]),
        "question_type": str(row["question_type"]),
        "question_focus": str(row["question_focus"]),
        "document_source": str(row["document_source"]),
        "document_url": str(row["document_url"])
    }

    documents.append(document)


# ---------------------------------------------------------
# 4. Save documents
# ---------------------------------------------------------

with open(output_path, "w", encoding="utf-8") as f:

    for document in documents:
        f.write(json.dumps(document, ensure_ascii=False) + "\n")


# ---------------------------------------------------------
# 5. Display information
# ---------------------------------------------------------

print("\nDocuments created:", len(documents))

print("\nExample document:")
print("-" * 60)
print(documents[0]["text"][:1000])
print("-" * 60)

print("\nDocument metadata:")
print("Category:", documents[0]["category"])
print("Question type:", documents[0]["question_type"])
print("Question focus:", documents[0]["question_focus"])

print("\nDocuments saved successfully!")
print("File:", output_path)

print("\n" + "=" * 60)
print("DOCUMENT PREPARATION COMPLETE")
print("=" * 60)