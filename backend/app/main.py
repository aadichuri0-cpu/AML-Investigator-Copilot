from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    UploadFile,
    File
)

from backend.app.api.schemas import (
    TransactionRequest,
    BatchTransactionRequest,
    RagQuestionRequest
)

from backend.app.ml.predict import (
    predict_transaction,
    predict_transactions
)

from backend.app.services.feature_engineering import (
    prepare_inference_features
)

from backend.app.rag.lifecycle import lifespan
from backend.app.rag.hybrid_search import hybrid_search
from backend.app.rag.generator import generate_answer

import pandas as pd
from io import BytesIO

app = FastAPI(
    title="AML Investigator Copilot",
    description="AI-assisted financial crime investigation platform",
    version="0.1.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {
        "message": "AML Investigator Copilot is running",
        "status": "healthy"
    }


@app.post("/predict")
def predict_single(transaction: TransactionRequest):

    try:
        result = predict_transaction(
            transaction.model_dump()
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@app.post("/predict/batch")
def predict_batch(request: BatchTransactionRequest):

    try:
        transactions = [
            transaction.model_dump()
            for transaction in request.transactions
        ]

        results = predict_transactions(transactions)

        return {
            "total_transactions": len(results),
            "results": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    try:
        contents = await file.read()

        df = pd.read_csv(BytesIO(contents))

        # Prepare raw transaction data
        prepared_transactions = prepare_inference_features(df)

        # Run batch inference
        results = predict_transactions(
            prepared_transactions.to_dict(orient="records")
        )

        return {
            "filename": file.filename,
            "total_transactions": len(results),
            "suspicious_transactions": sum(
                result["prediction"] == "suspicious"
                for result in results
            ),
            "results": results
        }

    except (ValueError, pd.errors.ParserError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    finally:
        await file.close()



@app.post("/rag/ask")
async def ask_rag(
    payload: RagQuestionRequest,
    request: Request
):
    try:
        # Step 1: Retrieve relevant document chunks
        retrieved_chunks = hybrid_search(
            question=payload.question,
            bm25=request.app.state.bm25,
            all_chunks=request.app.state.all_chunks,
            limit=payload.limit,
            client=request.app.state.qdrant_client
        )

        # Step 2: Generate an answer using Gemini
        result = await generate_answer(
            question=payload.question,
            retrieved_chunks=retrieved_chunks
        )

        # Step 3: Return the answer and its sources
        return {
            "question": payload.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": len(retrieved_chunks)
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        print(f"RAG endpoint error: {error}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the RAG question."
        )

