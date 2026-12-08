import json
import os

import faiss
import numpy as np
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

INDEX_PATH = "data/vectorstore/medical.index"
DOCUMENTS_PATH = "data/vectorstore/documents.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"

# Used only if GROQ_MODEL hits its daily token quota (a 429 from Groq).
# Smaller sibling model, kept on standby so the app degrades gracefully
# instead of surfacing a raw API error to the user.
FALLBACK_GROQ_MODEL = "openai/gpt-oss-20b"

TOP_K = 5


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. "
        "Make sure your .env file contains your Groq API key."
    )


# ============================================================
# INITIALIZE GROQ
# ============================================================

client = Groq(
    api_key=api_key,
    # The SDK's default (2 retries) honors Groq's Retry-After header on a
    # 429, which for a daily-quota error can be several minutes - making a
    # rate-limited request look hung. Fail fast instead, so the fallback
    # model in generate_answer() kicks in immediately.
    max_retries=0
)


# ============================================================
# LOAD FAISS INDEX
# ============================================================

print("Loading FAISS index...")

index = faiss.read_index(INDEX_PATH)

print(f"FAISS index loaded: {index.ntotal} vectors")


# ============================================================
# LOAD DOCUMENTS
# ============================================================

print("Loading medical documents...")

with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)

print(f"Documents loaded: {len(documents)}")


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded.")


# ============================================================
# RETRIEVAL FUNCTION
# ============================================================

def retrieve_documents(question, top_k=TOP_K):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        question_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        if idx >= len(documents):
            continue

        results.append(
            {
                "score": float(score),
                "index": int(idx),
                "document": documents[idx]
            }
        )

    return results


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(results):

    context_parts = []

    for i, result in enumerate(results, start=1):

        document = result["document"]

        question = document.get("question", "")

        # Our JSON data stores the complete medical information
        # inside the "text" field.
        answer = document.get("answer", "")

        if not answer:
            answer = document.get("text", "")

        source = document.get(
            "document_source",
            "Unknown"
        )

        source_url = document.get(
            "document_url",
            ""
        )

        context_parts.append(
            f"""
SOURCE {i}

Original Question:
{question}

Medical Information:
{answer}

Source:
{source}

Source URL:
{source_url}
"""
        )

    return "\n".join(context_parts)


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(question, context):

    system_prompt = """
You are a medical information assistant for an educational
Retrieval-Augmented Generation system.

Your job is to answer the user's question using ONLY the
medical information provided in the retrieved context.

Rules:

1. Do not invent medical facts that are not supported by the context.
2. If the context does not contain enough information, reply
   with exactly this sentence and nothing else:
   "I could not find relevant information in the medical
   knowledge base to answer this question."
3. Give a clear and concise answer.
4. Do not claim to diagnose the user.
5. Remind the user that the system is educational and not a substitute
   for professional medical advice when appropriate.
6. Prefer information directly relevant to the user's question.
7. If multiple retrieved sources contain relevant information,
   combine them carefully without inventing additional facts.
"""

    user_prompt = f"""
Medical context:

{context}

User question:

{question}

Using the medical context above, provide a clear answer.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    try:

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=700
        )

        model_used = GROQ_MODEL

    except RateLimitError:

        # Primary model is out of daily quota - fall back to the smaller
        # sibling model rather than surfacing a raw API error to the user.
        response = client.chat.completions.create(
            model=FALLBACK_GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=700,
            reasoning_effort="low"
        )

        model_used = FALLBACK_GROQ_MODEL

    return response.choices[0].message.content, model_used


# ============================================================
# COMPLETE RAG PIPELINE
# ============================================================

def ask_medical_question(question):

    print("\nSearching medical knowledge base...")

    results = retrieve_documents(question)

    if not results:
        return (
            "I could not find relevant information "
            "in the medical knowledge base.",
            []
        )

    context = build_context(results)

    answer, _ = generate_answer(
        question,
        context
    )

    return answer, results


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("          MEDICAL RAG ASSISTANT")
    print("=" * 70)

    print("\nKnowledge base:")
    print(f"FAISS vectors: {index.ntotal}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"LLM: {GROQ_MODEL}")

    print("\nType 'exit' to stop.")

    while True:

        question = input(
            "\nAsk a medical question: "
        ).strip()

        if question.lower() == "exit":

            print(
                "\nExiting Medical RAG Assistant."
            )

            break

        if not question:

            print(
                "Please enter a question."
            )

            continue

        try:

            answer, results = ask_medical_question(
                question
            )

            # =================================================
            # ANSWER
            # =================================================

            print("\n" + "=" * 70)
            print("ANSWER")
            print("=" * 70)

            print(answer)

            # =================================================
            # RETRIEVED SOURCES
            # =================================================

            print("\n" + "=" * 70)
            print("RETRIEVED SOURCES")
            print("=" * 70)

            if not results:

                print(
                    "No relevant sources were retrieved."
                )

                continue

            for i, result in enumerate(
                results,
                start=1
            ):

                document = result["document"]

                question_text = document.get(
                    "question",
                    ""
                )

                medical_information = document.get(
                    "answer",
                    ""
                )

                # Your dataset uses "text"
                # when "answer" is unavailable.
                if not medical_information:

                    medical_information = document.get(
                        "text",
                        ""
                    )

                source = document.get(
                    "document_source",
                    "Unknown"
                )

                source_url = document.get(
                    "document_url",
                    ""
                )

                print("\n" + "-" * 70)

                print(
                    f"SOURCE {i}"
                )

                print(
                    f"Similarity: "
                    f"{result['score']:.4f}"
                )

                print(
                    f"\nOriginal Question:\n"
                    f"{question_text}"
                )

                print(
                    f"\nMedical Information:\n"
                    f"{medical_information}"
                )

                print(
                    f"\nSource:\n"
                    f"{source}"
                )

                if source_url:

                    print(
                        f"\nSource URL:\n"
                        f"{source_url}"
                    )

                print("-" * 70)

        except Exception as e:

            print("\nERROR:")
            print(str(e))