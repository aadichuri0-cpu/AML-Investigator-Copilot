import asyncio

from backend.app.evaluation.answer_dataset import ANSWER_EVALUATION_DATASET
from backend.app.evaluation.answer_evaluator import evaluate_answer

from backend.app.rag.generator import generate_answer, build_context
from backend.app.rag.bm25_indexer import load_bm25_index
from backend.app.rag.hybrid_search import hybrid_search
from backend.app.rag.vector_store import get_qdrant_client

async def run_evaluation():

    # 1. Load retrieval resources
    bm25, all_chunks = load_bm25_index()
    client = get_qdrant_client()

    if not ANSWER_EVALUATION_DATASET:
        raise ValueError("Evaluation dataset cannot be empty.")

    faithfulness_scores = []
    relevance_scores = []

    try:
        # 2. Process every evaluation question
        for item in ANSWER_EVALUATION_DATASET:

            question = item["question"]
            reference_answer = item["reference_answer"]

            print("\n" + "=" * 60)
            print("QUESTION:", question)
            print("=" * 60)

            # 3. Retrieve relevant document chunks
            retrieved_chunks = hybrid_search(
                question=question,
                bm25=bm25,
                all_chunks=all_chunks,
                limit=5,
                client=client
            )

            # 4. Generate the answer
            generated_result = await generate_answer(
                question=question,
                retrieved_chunks=retrieved_chunks
            )

            answer = generated_result["answer"]

            # 5. Build the same context used by the generator
            context, _ = build_context(retrieved_chunks)

            # 6. Evaluate the generated answer
            evaluation = await evaluate_answer(
                question=question,
                context=context,
                answer=answer,
                reference_answer=reference_answer
            )

            # 7. Store evaluation scores
            faithfulness_scores.append(evaluation["faithfulness"])
            relevance_scores.append(evaluation["answer_relevance"])

            # 8. Display results
            print("\nGENERATED ANSWER:")
            print(answer)

            print("\nEVALUATION:")
            print("Faithfulness:", evaluation["faithfulness"])
            print("Answer relevance:", evaluation["answer_relevance"])
            print("Reason:", evaluation["reason"])

        # 9. Calculate average scores
        average_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
        average_relevance = sum(relevance_scores) / len(relevance_scores)

        print("\n" + "=" * 60)
        print("FINAL EVALUATION RESULTS")
        print("=" * 60)

        print(f"Average Faithfulness: {average_faithfulness:.2%}")
        print(f"Average Answer Relevance: {average_relevance:.2%}")

    finally:
        client.close()

if __name__ == "__main__":
    asyncio.run(run_evaluation())