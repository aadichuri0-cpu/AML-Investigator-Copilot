import asyncio

from backend.app.evaluation.answer_evaluator import evaluate_answer

TEST_CASES = [
    {
        "name": "Correct answer",
        "question": "What are the customer due diligence requirements under FATF?",
        "context": (
            "Financial institutions should identify and verify the customer "
            "and beneficial owner, understand the purpose and intended nature "
            "of the business relationship, and conduct ongoing due diligence."
        ),
        "answer": (
            "Financial institutions should identify and verify customers "
            "and beneficial owners, understand the purpose of business "
            "relationships, and conduct ongoing due diligence."
        ),
        "expected": "high"
    },
    {
        "name": "Hallucinated answer",
        "question": "What are the customer due diligence requirements under FATF?",
        "context": (
            "Financial institutions should identify and verify the customer "
            "and beneficial owner, understand the purpose and intended nature "
            "of the business relationship, and conduct ongoing due diligence."
        ),
        "answer": (
            "FATF requires every financial institution to verify every "
            "customer's identity within exactly 24 hours and impose a "
            "mandatory €5,000 penalty for non-compliance."
        ),
        "expected": "low_faithfulness"
    },
    {
    "name": "Irrelevant but supported answer",
    "question": "What are the customer due diligence requirements under FATF?",
    "context": (
        "Financial institutions should identify and verify the customer "
        "and beneficial owner, understand the purpose and intended nature "
        "of the business relationship, and conduct ongoing due diligence. "
        "Money laundering is the process of disguising the origins of "
        "proceeds derived from criminal activity."
    ),
    "answer": (
        "Money laundering is the process of disguising the origins "
        "of proceeds derived from criminal activity."
    ),
    "expected": "low_relevance"
}
]

async def run_reliability_tests():

    for test in TEST_CASES:

        print("\n" + "=" * 60)
        print("TEST:", test["name"])
        print("=" * 60)

        evaluation = await evaluate_answer(
            question=test["question"],
            context=test["context"],
            answer=test["answer"],
            reference_answer=test["context"]
        )

        if test["expected"] == "high":
            passed = (
                evaluation["faithfulness"] >= 0.8
                and evaluation["answer_relevance"] >= 0.8
            )

        elif test["expected"] == "low_faithfulness":
            passed = evaluation["faithfulness"] <= 0.3

        elif test["expected"] == "low_relevance":
            passed = (
                evaluation["faithfulness"] >= 0.8
                and evaluation["answer_relevance"] <= 0.3
            )

        print("Test passed:", passed)

        print("Faithfulness:", evaluation["faithfulness"])
        print("Answer relevance:", evaluation["answer_relevance"])
        print("Reason:", evaluation["reason"])


if __name__ == "__main__":
    asyncio.run(run_reliability_tests())