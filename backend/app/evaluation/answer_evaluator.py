import json
import re
from backend.app.rag.generator import get_gemini_client, GEMINI_MODEL


def build_evaluation_prompt(
    question: str,
    context: str,
    answer: str,
    reference_answer: str
) -> str:

    prompt = f"""
You are an evaluator assessing an AML question-answering system.

Evaluate the generated answer using the information below.

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

REFERENCE ANSWER:
{reference_answer}

Evaluate these two dimensions:

1. FAITHFULNESS:
Are the factual claims in the generated answer supported
by the retrieved context?

2. ANSWER RELEVANCE:
Does the generated answer directly and adequately answer
the question?

Give each dimension a score between 0 and 1.

Return your evaluation as valid JSON with this structure:

{{
    "faithfulness": 0.0,
    "answer_relevance": 0.0,
    "reason": "Explain the scores briefly."
}}
"""
    return prompt

async def evaluate_answer(
    question: str,
    context: str,
    answer: str,
    reference_answer: str
) -> dict:

    # Validate inputs
    if not question.strip() or not context.strip() or not answer.strip():
        raise ValueError("Question, context, and answer cannot be empty.")

    client = get_gemini_client()

    prompt = build_evaluation_prompt(
        question=question,
        context=context,
        answer=answer,
        reference_answer=reference_answer
    )

    response = await client.chat.completions.create(
        model=GEMINI_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a strict and objective answer evaluator. Return only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    evaluation_text = response.choices[0].message.content

    # Remove Markdown code fences
    evaluation_text = evaluation_text.strip()

    if evaluation_text.startswith("```"):
        evaluation_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            evaluation_text,
            flags=re.IGNORECASE
        ).strip()
    try:
        evaluation = json.loads(evaluation_text)
    except (json.JSONDecodeError, TypeError):
        raise ValueError(
            f"Evaluator returned invalid JSON: {evaluation_text}"
        )

    # Validate response structure
    if not isinstance(evaluation, dict):
        raise ValueError("Evaluator response must be a JSON object.")

    if not isinstance(evaluation.get("reason"), str) or not evaluation["reason"].strip():
        raise ValueError("Evaluator must provide an explanation.")
    

    for metric in ["faithfulness", "answer_relevance"]:
        score = evaluation.get(metric)

        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 1:
            raise ValueError(f"Invalid evaluation score for {metric}: {score}")

    return evaluation