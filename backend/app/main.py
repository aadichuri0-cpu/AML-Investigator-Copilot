from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    UploadFile,
    File
)

import json
from sqlalchemy import desc
from backend.app.database.connection import SessionLocal
from backend.app.database.models import Investigation


from backend.app.api.schemas import (
    TransactionRequest,
    BatchTransactionRequest,
    RagQuestionRequest
)
from fastapi import Query

from sqlalchemy import desc

from backend.app.api.schemas import (
    TransactionRequest,
    BatchTransactionRequest,
    RagQuestionRequest,
    InvestigationReviewRequest
)
from backend.app.ml.predict import (
    predict_transaction,
    predict_transactions
)
from backend.app.evaluation.runner import run_evaluation

from backend.app.services.feature_engineering import (
    prepare_inference_features
)

from backend.app.rag.lifecycle import lifespan
from backend.app.rag.hybrid_search import hybrid_search
from backend.app.rag.generator import generate_answer

import pandas as pd
from io import BytesIO
from uuid import uuid4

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

@app.post("/investigate")
async def investigate_transaction(
    transaction: TransactionRequest,
    request: Request
):
    try:
        # Step 1: Convert request into a dictionary
        transaction_data = transaction.model_dump()

        # Step 2: Prepare initial investigation state
        initial_state = {
            "transaction_id": f"TXN-{uuid4().hex[:8].upper()}",
            "transaction_data": transaction_data,
            "risk_score": None,
            "risk_prediction": None,
            "risk_threshold": None,
            "retrieved_documents": [],
            "investigation_report": None,
            "investigation_summary": None
        }

        # Step 3: Prepare shared runtime context
        context = {
            "bm25": request.app.state.bm25,
            "all_chunks": request.app.state.all_chunks,
            "qdrant_client": request.app.state.qdrant_client
        }

        # Step 4: Execute LangGraph
        result = await request.app.state.investigation_graph.ainvoke(
            initial_state,
            context=context
        )


        # Step 5: Save investigation into MySQL

        db = SessionLocal()

        try:
            investigation = Investigation(
                transaction_id=result["transaction_id"],

                transaction_data=json.dumps(
                    transaction_data,
                    default=str
                ),

                risk_score=float(result["risk_score"]),

                risk_prediction=result["risk_prediction"],

                risk_threshold=result["risk_threshold"],

                investigation_summary=result["investigation_summary"],

                investigation_report=json.dumps(
                    result["investigation_report"],
                    default=str
                ),

                retrieved_documents=json.dumps(
                    result["retrieved_documents"],
                    default=str
                )
            )

            db.add(investigation)
            db.commit()

        except Exception as error:
            db.rollback()
            print(f"MySQL save error: {repr(error)}")
            raise

        finally:
            db.close()

        # Step 6: Return investigation results

        return {
            "transaction_id": result["transaction_id"],
            "risk_score": result["risk_score"],
            "risk_prediction": result["risk_prediction"],
            "risk_threshold": result["risk_threshold"],
            "investigation_summary": result["investigation_summary"],
            "investigation_report": result["investigation_report"],
            "retrieved_documents": result["retrieved_documents"]
        }


    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except HTTPException:
        raise

    except Exception as error:
        print(f"Investigation endpoint error: {error}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred during the investigation."
        )


@app.get("/investigations")
def get_investigations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0)
):
    db = SessionLocal()

    try:
        total = db.query(Investigation).count()

        investigations = (
            db.query(Investigation)
            .order_by(desc(Investigation.created_at))
            .offset(offset)
            .limit(limit)
            .all()
        )

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "investigations": [
                {
                    "transaction_id": item.transaction_id,
                    "risk_score": item.risk_score,
                    "risk_prediction": item.risk_prediction,
                    "risk_threshold": item.risk_threshold,
                    "review_status": item.review_status,
                    "created_at": item.created_at.isoformat()
                }
                for item in investigations
            ]
        }

    finally:
        db.close()


@app.get("/investigations/{transaction_id}")
def get_investigation(transaction_id: str):

    db = SessionLocal()

    try:
        investigation = (
            db.query(Investigation)
            .filter(
                Investigation.transaction_id == transaction_id
            )
            .first()
        )

        if investigation is None:
            raise HTTPException(
                status_code=404,
                detail="Investigation not found."
            )

        return {
            "transaction_id": investigation.transaction_id,

            "transaction_data": json.loads(
                investigation.transaction_data
            ),

            "risk_score": investigation.risk_score,
            "risk_prediction": investigation.risk_prediction,
            "risk_threshold": investigation.risk_threshold,

            "investigation_summary": investigation.investigation_summary,

            "investigation_report": json.loads(
                investigation.investigation_report
            ) if investigation.investigation_report else None,

            "retrieved_documents": json.loads(
                investigation.retrieved_documents
            ) if investigation.retrieved_documents else [],

            "review_status": investigation.review_status,
            "review_notes": investigation.review_notes,

            "created_at": investigation.created_at.isoformat()
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Stored investigation data could not be decoded."
        )

    finally:
        db.close()



@app.patch("/investigations/{transaction_id}/review")
def update_investigation_review(
    transaction_id: str,
    review: InvestigationReviewRequest
):

    db = SessionLocal()

    try:
        investigation = (
            db.query(Investigation)
            .filter(
                Investigation.transaction_id == transaction_id
            )
            .first()
        )

        if investigation is None:
            raise HTTPException(
                status_code=404,
                detail="Investigation not found."
            )

        investigation.review_status = review.review_status
        investigation.review_notes = review.review_notes

        db.commit()
        db.refresh(investigation)

        return {
            "message": "Investigation review updated successfully.",
            "transaction_id": investigation.transaction_id,
            "review_status": investigation.review_status,
            "review_notes": investigation.review_notes
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()



@app.post("/evaluation/run")
async def evaluate_system(request: Request):

    try:
        # Reuse resources already loaded by FastAPI
        result = await run_evaluation(
            bm25=request.app.state.bm25,
            all_chunks=request.app.state.all_chunks,
            client=request.app.state.qdrant_client
        )

        return {
            "status": "completed",
            "results": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        print(f"Evaluation endpoint error: {repr(error)}")

        raise HTTPException(
            status_code=500,
            detail="Evaluation could not be completed."
        )
