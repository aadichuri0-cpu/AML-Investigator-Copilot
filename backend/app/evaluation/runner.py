
from pathlib import Path

from backend.app.evaluation.retrieval_dataset import EVALUATION_DATASET
from backend.app.evaluation.answer_dataset import ANSWER_EVALUATION_DATASET
from backend.app.evaluation.answer_evaluator import evaluate_answer

from backend.app.rag.generator import generate_answer, build_context
from backend.app.rag.hybrid_search import hybrid_search


async def run_evaluation(bm25, all_chunks, client):

    retrieval_results = []
    answer_results = []

    # -----------------------------------------
    # 1. Retrieval Evaluation: Recall@5
    # -----------------------------------------

    for item in EVALUATION_DATASET:

        question = item["question"]
        relevant_pages = {
            (filename, page)
            for filename, page in item["relevant_pages"]
        }

        retrieved_chunks = hybrid_search(
            question=question,
            bm25=bm25,
            all_chunks=all_chunks,
            limit=5,
            client=client
        )

        retrieved_pages = {
            (
                Path(chunk["source"]).name,
                chunk["page_number"]
            )
            for chunk in retrieved_chunks
        }

        matched_pages = relevant_pages.intersection(
            retrieved_pages
        )

        recall = (
            len(matched_pages) / len(relevant_pages)
            if relevant_pages else 0
        )

        retrieval_results.append({
            "question": question,
            "recall_at_5": recall,
            "relevant_pages": len(relevant_pages),
            "retrieved_relevant_pages": len(matched_pages),
            "matched_pages": [
                {
                    "source": filename,
                    "page": page
                }
                for filename, page in sorted(matched_pages)
            ]
        })

    # -----------------------------------------
    # 2. Answer Evaluation
    # -----------------------------------------

    for item in ANSWER_EVALUATION_DATASET:

        question = item["question"]
        reference_answer = item["reference_answer"]

        retrieved_chunks = hybrid_search(
            question=question,
            bm25=bm25,
            all_chunks=all_chunks,
            limit=5,
            client=client
        )

        generated_result = await generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks
        )

        answer = generated_result["answer"]

        context, _ = build_context(retrieved_chunks)

        evaluation = await evaluate_answer(
            question=question,
            context=context,
            answer=answer,
            reference_answer=reference_answer
        )

        answer_results.append({
            "question": question,
            "generated_answer": answer,
            "faithfulness": evaluation["faithfulness"],
            "answer_relevance": evaluation["answer_relevance"],
            "reason": evaluation["reason"]
        })

    # -----------------------------------------
    # 3. Calculate Average Scores
    # -----------------------------------------

    average_recall = (
        sum(item["recall_at_5"] for item in retrieval_results)
        / len(retrieval_results)
    )

    average_faithfulness = (
        sum(item["faithfulness"] for item in answer_results)
        / len(answer_results)
    )

    average_relevance = (
        sum(item["answer_relevance"] for item in answer_results)
        / len(answer_results)
    )

    return {
        "summary": {
            "average_recall_at_5": average_recall,
            "average_faithfulness": average_faithfulness,
            "average_answer_relevance": average_relevance,
            "retrieval_questions": len(retrieval_results),
            "answer_questions": len(answer_results)
        },
        "retrieval_results": retrieval_results,
        "answer_results": answer_results
    }
