
from fastapi import FastAPI, HTTPException

from backend.app.api.schemas import (
    TransactionRequest,
    BatchTransactionRequest,
)

from backend.app.ml.predict import (
    predict_transaction,
    predict_transactions,
)

import pandas as pd

from io import BytesIO
from fastapi import UploadFile, File

from backend.app.services.feature_engineering import (
    prepare_inference_features
)


app = FastAPI(
    title="AML Investigator Copilot",
    description="AI-assisted financial crime investigation platform",
    version="0.1.0"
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
