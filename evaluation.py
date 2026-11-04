import json
import random
import re
import time
import os

from groq import RateLimitError

import rag
from backend.database.migrations import init_db
from backend.services import evaluation_service


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_PATH = "data/evaluation_results.json"

RANDOM_SEED = 42

# Retrieval is evaluated across all of these K values in one pass.
TOPK_SWEEP = [1, 3, 5, 10, 20]
MAX_K = max(TOPK_SWEEP)

# Retrieval-only checks are cheap (no LLM calls), so we can afford more samples.
NUM_RETRIEVAL_SAMPLES = 200

# Groundedness calls the LLM twice per question (answer + judge), so keep it small.
# Answer generation uses rag.GROQ_MODEL, a reasoning model whose daily token
# quota is shared with normal app usage - keep this conservative so a routine
# re-run of evaluation.py doesn't eat into that budget.
NUM_GROUNDEDNESS_SAMPLES = 10

# The judge only needs to output a single digit, so a plain instruct model is
# used instead of rag.GROQ_MODEL (a reasoning model) - reasoning models spend
# their token budget on hidden chain-of-thought before the visible answer,
# which silently starves a short response like this one. A separate model
# also means judging draws from its own quota instead of competing with the
# answer-generation model's.
JUDGE_MODEL = "allam-2-7b"


# ============================================================
# GROUNDEDNESS JUDGE
# ============================================================
# LLM-as-judge: rates whether the generated answer's claims are actually
# supported by the retrieved context, on a 1-5 scale. This is a proxy for
# groundedness, not verified medical accuracy - it should be reported as such.
# ============================================================

def score_groundedness(question, context, answer):

    judge_prompt = f"""
You are evaluating whether a generated medical answer is fully supported
by the retrieved context it was based on.

Retrieved context:
{context}

Generated answer:
{answer}

Question:
{question}

Rate how well the generated answer is supported by the retrieved context,
on a scale from 1 to 5:

1 = Not grounded - the answer contains claims unsupported by the context
3 = Partially grounded - some claims are unsupported
5 = Fully grounded - every claim is supported by the context

Respond with ONLY a single integer from 1 to 5. No other text.
"""

    response = rag.client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {
                "role": "user",
                "content": judge_prompt
            }
        ],
        temperature=0,
        max_completion_tokens=10
    )

    text = response.choices[0].message.content.strip()

    match = re.search(r"[1-5]", text)

    if match:
        return int(match.group())

    return None


# ============================================================
# MAIN EVALUATION RUN
# ============================================================
# Wrapped in a function (rather than module-level code) so this file can be
# imported safely - e.g. to reuse score_groundedness() - without triggering
# a full 200-question retrieval sweep and 20 LLM calls as a side effect.
# ============================================================

def run_evaluation():

    run_start = time.perf_counter()

    init_db()

    print("\n" + "=" * 70)
    print("                 MEDRAG EVALUATION SYSTEM")
    print("=" * 70)

    print(f"\nFAISS vectors: {rag.index.ntotal}")
    print(f"Documents loaded: {len(rag.documents)}")


    # ========================================================
    # SAMPLE EVALUATION QUESTIONS
    # ========================================================

    random.seed(RANDOM_SEED)

    all_indices = list(range(len(rag.documents)))

    retrieval_sample_size = min(NUM_RETRIEVAL_SAMPLES, len(all_indices))

    sampled_indices = random.sample(all_indices, retrieval_sample_size)

    print(
        f"\nEvaluating retrieval on "
        f"{retrieval_sample_size} randomly sampled questions "
        f"(seed={RANDOM_SEED})..."
    )


    # ========================================================
    # RETRIEVAL EVALUATION (TOP-K SWEEP)
    # ========================================================
    # A single FAISS search per question at MAX_K is enough to compute
    # Hit@K and MRR for every smaller K in TOPK_SWEEP.
    # ========================================================

    hits_by_k = {k: 0 for k in TOPK_SWEEP}

    reciprocal_ranks = []

    retrieval_times = []

    top1_similarity_scores = []

    evaluated_count = 0

    for count, doc_index in enumerate(sampled_indices, start=1):

        document = rag.documents[doc_index]

        question = document.get("question", "").strip()

        if not question:
            continue

        start_time = time.perf_counter()

        results = rag.retrieve_documents(question, top_k=MAX_K)

        end_time = time.perf_counter()

        retrieval_times.append(end_time - start_time)

        retrieved_indices = [result["index"] for result in results]

        if results:
            top1_similarity_scores.append(results[0]["score"])

        for k in TOPK_SWEEP:

            if doc_index in retrieved_indices[:k]:
                hits_by_k[k] += 1

        if doc_index in retrieved_indices:

            rank = retrieved_indices.index(doc_index) + 1

            reciprocal_ranks.append(1 / rank)

        else:

            reciprocal_ranks.append(0)

        evaluated_count += 1

        print(
            f"\rRetrieval evaluated {count}/{retrieval_sample_size}",
            end=""
        )

    print()

    if evaluated_count == 0:

        print("\nNo valid evaluation questions found.")

        return

    hit_rate_by_k = {
        k: hits_by_k[k] / evaluated_count
        for k in TOPK_SWEEP
    }

    mrr_score = sum(reciprocal_ranks) / evaluated_count

    average_retrieval_time = sum(retrieval_times) / len(retrieval_times)


    # ========================================================
    # GROUNDEDNESS EVALUATION (LLM-AS-JUDGE)
    # ========================================================

    groundedness_sample_size = min(
        NUM_GROUNDEDNESS_SAMPLES,
        len(sampled_indices)
    )

    groundedness_indices = sampled_indices[:groundedness_sample_size]

    print(
        f"\nScoring groundedness on "
        f"{groundedness_sample_size} sampled answers..."
    )

    print(
        "(Calls the LLM twice per question: once to answer, once to judge.)"
    )

    groundedness_scores = []

    groundedness_samples = []

    for count, doc_index in enumerate(groundedness_indices, start=1):

        document = rag.documents[doc_index]

        question = document.get("question", "").strip()

        if not question:
            continue

        # The fallback and judge models have low per-minute (not daily)
        # token limits, which back-to-back requests can trip - retry once
        # after a short wait rather than skipping the question outright.
        for attempt in range(2):

            try:

                results = rag.retrieve_documents(question, top_k=rag.TOP_K)

                context = rag.build_context(results)

                answer, _ = rag.generate_answer(question, context)

                score = score_groundedness(question, context, answer)

                break

            except RateLimitError as e:

                if attempt == 0:

                    print(f"\nRate limited, retrying in 20s: {e}")

                    time.sleep(20)

                else:

                    print(f"\nSkipping question after retry: {e}")

                    answer = None

            except Exception as e:

                print(f"\nSkipping question due to error: {e}")

                answer = None

                break

        if answer is None:
            continue

        if score is not None:
            groundedness_scores.append(score)

        groundedness_samples.append(
            {
                "question": question,
                "answer": answer[:500],
                "groundedness_score": score
            }
        )

        print(
            f"\rGroundedness scored {count}/{groundedness_sample_size}",
            end=""
        )

    print()

    average_groundedness = (
        sum(groundedness_scores) / len(groundedness_scores)
        if groundedness_scores else None
    )


    # ========================================================
    # CREATE RESULTS OBJECT
    # ========================================================

    evaluation_results = {

        "evaluation_questions":
            evaluated_count,

        "faiss_vectors":
            rag.index.ntotal,

        "top_k":
            rag.TOP_K,

        "embedding_model":
            rag.EMBEDDING_MODEL,

        "hit_at_1":
            hit_rate_by_k[1],

        "hit_at_3":
            hit_rate_by_k[3],

        "hit_at_5":
            hit_rate_by_k[5],

        "mrr":
            mrr_score,

        "average_retrieval_time_ms":
            average_retrieval_time * 1000,

        "topk_sweep":
            {str(k): v for k, v in hit_rate_by_k.items()},

        "similarity_scores_top1":
            top1_similarity_scores,

        "groundedness_score":
            average_groundedness,

        "groundedness_sample_size":
            len(groundedness_scores),

        "groundedness_samples":
            groundedness_samples,

        "evaluation_timestamp":
            time.strftime("%Y-%m-%d %H:%M:%S")
    }


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        os.path.dirname(RESULTS_PATH),
        exist_ok=True
    )

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            evaluation_results,
            f,
            indent=4
        )


    # ========================================================
    # PERSIST TO DATABASE
    # ========================================================
    # The JSON file above stays the "latest run" cache the dashboard
    # already reads; this additionally records the run in the
    # database so historical runs accumulate and stay comparable.
    # ========================================================

    execution_time = time.perf_counter() - run_start

    evaluation_service.save_evaluation_run(
        hit_at_1=hit_rate_by_k[1],
        hit_at_3=hit_rate_by_k[3],
        hit_at_5=hit_rate_by_k[5],
        mrr=mrr_score,
        total_questions=evaluated_count,
        embedding_model=rag.EMBEDDING_MODEL,
        dataset_name="MedQuAD chunks",
        retrieval_configuration={
            "topk_sweep_values": TOPK_SWEEP,
            "num_retrieval_samples": NUM_RETRIEVAL_SAMPLES,
            "num_groundedness_samples": NUM_GROUNDEDNESS_SAMPLES,
            "random_seed": RANDOM_SEED
        },
        groundedness_score=average_groundedness,
        groundedness_sample_size=len(groundedness_scores),
        execution_time=execution_time
    )


    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\n\n" + "=" * 70)
    print("                    EVALUATION RESULTS")
    print("=" * 70)

    print(f"\nEvaluation questions : {evaluated_count}")
    print(f"FAISS vectors        : {rag.index.ntotal}")

    print("\nRetrieval Accuracy (Hit@K)")
    print("-" * 70)

    for k in TOPK_SWEEP:
        print(f"Hit@{k:<3}: {hit_rate_by_k[k]:.4f}")

    print(f"\nMRR                  : {mrr_score:.4f}")

    print("\nPerformance Metrics")
    print("-" * 70)
    print(f"Average Retrieval Time : {average_retrieval_time * 1000:.2f} ms")

    print("\nGroundedness (LLM-judged, not verified medical accuracy)")
    print("-" * 70)

    if average_groundedness is not None:
        print(
            f"Average groundedness : "
            f"{average_groundedness:.2f} / 5 "
            f"(n={len(groundedness_scores)})"
        )
    else:
        print("Average groundedness : unavailable (no valid scores)")

    print(f"\nEvaluation results saved to:\n{RESULTS_PATH}")
    print(f"Also recorded in database (data/medrag.db), execution time: "
          f"{execution_time:.2f}s")

    print("\n" + "=" * 70)
    print("                 EVALUATION COMPLETE")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_evaluation()
