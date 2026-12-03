
import os
from functools import lru_cache

from dotenv import load_dotenv
from openai import AsyncOpenAI
import re

# Load environment variables from .env
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

GEMINI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)


@lru_cache(maxsize=1)
def get_gemini_client():
    """
    Create and cache the Gemini API client.
    """

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    return AsyncOpenAI(
        api_key=GEMINI_API_KEY,
        base_url=GEMINI_BASE_URL
    )


def build_context(retrieved_chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Convert retrieved document chunks into context for the LLM.
    """

    context_parts = []
    sources = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        source_id = index

        context_parts.append(
            f"""
[SOURCE {source_id}]
Document: {chunk['source']}
Page: {chunk['page_number']}

Content:
{chunk['text']}
"""
        )

        sources.append({
            "source_id": source_id,
            "source": chunk["source"],
            "page_number": chunk["page_number"]
        })

    context = "\n\n".join(context_parts)

    return context, sources


async def generate_answer(
    question: str,
    retrieved_chunks: list[dict]
) -> dict:
    """
    Generate an answer grounded in retrieved FATF documents.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return {
            "answer": "I could not find relevant information in the available documents.",
            "sources": []
        }

    client = get_gemini_client()

    context, sources = build_context(retrieved_chunks)

    system_prompt = """
You are CyberFusion, an AML investigation assistant.

Your task is to answer investigator questions using ONLY
the document context provided by the user.

Rules:

1. Base your answer strictly on the supplied context.
2. Do not invent regulations, facts, or requirements.
3. If the context does not contain enough information,
   clearly say that the available documents do not provide
   sufficient information.
4. Explain the answer clearly and professionally.
5. Cite the supporting sources using their source IDs,
   for example [SOURCE 1] or [SOURCE 2].
6. Do not invent page numbers or document names.
7. Distinguish between what the document explicitly states
   and any reasonable interpretation.
8. Preserve the exact strength of regulatory language.
   Do not change "should" into "must", "may" into "should",
   or otherwise strengthen or weaken an obligation.

9. Distinguish mandatory requirements, recommendations,
   permissions, and discretionary actions.

10. Every factual claim about FATF requirements must be
    supported by the retrieved context.
"""

    user_prompt = f"""
INVESTIGATOR QUESTION:

{question}

RETRIEVED DOCUMENT CONTEXT:

{context}

Answer the investigator's question using the rules provided.
Include source citations in your answer.
"""

    response = await client.chat.completions.create(
        model=GEMINI_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2
    )

    
    answer = response.choices[0].message.content

    # Find all source IDs cited by Gemini
    cited_source_ids = {
        int(source_id)
        for source_id in re.findall(
            r"\[SOURCE\s+(\d+)\]",
            answer
        )
    }

    # Keep only the sources cited in the answer
    cited_sources = [
        source
        for source in sources
        if source["source_id"] in cited_source_ids
    ]

    return {
        "answer": answer,
        "sources": cited_sources
    }

