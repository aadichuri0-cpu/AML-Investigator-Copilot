
import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI
from backend.app.main import app
import backend.app.main as main
from io import BytesIO

client = TestClient(app)


# Reusable sample transaction
TRANSACTION = {
    "timestamp": "2022-09-01 00:21:00",
    "from_bank": "Saudi Arabia Bank #4",
    "from_country": "US",
    "to_bank": "Saudi Arabia Bank #4",
    "to_country": "US",
    "receiving_currency": "SAR",
    "payment_currency": "SAR",
    "payment_format": "Reinvestment",
    "amount_received": 4945.89,
    "amount_paid": 4945.89
}


def test_health_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_single_prediction(monkeypatch):

    expected_result = {
        "prediction": "not_suspicious",
        "probability": 0.006,
        "threshold": 0.4
    }

    def mock_predict(transaction):
        return expected_result

    monkeypatch.setattr(
        main,
        "predict_transaction",
        mock_predict
    )

    response = client.post(
        "/predict",
        json=TRANSACTION
    )

    assert response.status_code == 200
    assert response.json() == expected_result


def test_batch_prediction(monkeypatch):

    expected_results = [
        {
            "prediction": "not_suspicious",
            "probability": 0.006,
            "threshold": 0.4
        },
        {
            "prediction": "suspicious",
            "probability": 0.85,
            "threshold": 0.4
        }
    ]

    def mock_predict_batch(transactions):
        return expected_results

    monkeypatch.setattr(
        main,
        "predict_transactions",
        mock_predict_batch
    )

    response = client.post(
        "/predict/batch",
        json={
            "transactions": [
                TRANSACTION,
                TRANSACTION
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_transactions"] == 2
    assert len(data["results"]) == 2


def test_invalid_transaction():

    invalid_transaction = TRANSACTION.copy()

    # Remove a required field
    del invalid_transaction["amount_received"]

    response = client.post(
        "/predict",
        json=invalid_transaction
    )

    assert response.status_code == 422


def test_unexpected_transaction_field():

    invalid_transaction = TRANSACTION.copy()

    invalid_transaction["unknown_field"] = "unexpected"

    response = client.post(
        "/predict",
        json=invalid_transaction
    )

    assert response.status_code == 422


@pytest.fixture
def mock_rag_resources():
    app.state.bm25 = object()
    app.state.all_chunks = []
    app.state.qdrant_client = object()

    yield

    for attribute in ("bm25", "all_chunks", "qdrant_client"):
        if hasattr(app.state, attribute):
            delattr(app.state, attribute)


def test_rag_ask_success(monkeypatch, mock_rag_resources):

    async def mock_generate_answer(question, retrieved_chunks):
        return {
            "answer": "FATF recommends customer due diligence.",
            "sources": [
                {"source": "fatf_recommendations.pdf", "page_number": 15}
            ]
        }

    def mock_hybrid_search(**kwargs):
        return [{"text": "CDD guidance", "source": "fatf_recommendations.pdf"}]

    monkeypatch.setattr(main, "hybrid_search", mock_hybrid_search)
    monkeypatch.setattr(main, "generate_answer", mock_generate_answer)

    response = client.post(
        "/rag/ask",
        json={"question": "What is customer due diligence?", "limit": 5}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"]
    assert len(data["sources"]) == 1
    assert data["retrieved_chunks"] == 1


def test_rag_question_too_short():
    response = client.post(
        "/rag/ask",
        json={"question": "Hi"}
    )

    assert response.status_code == 422



@pytest.fixture
def mock_rag_resources():
    app.state.bm25 = object()
    app.state.all_chunks = []
    app.state.qdrant_client = object()

    yield

    for attribute in ("bm25", "all_chunks", "qdrant_client"):
        if hasattr(app.state, attribute):
            delattr(app.state, attribute)


def test_rag_ask_success(monkeypatch, mock_rag_resources):

    async def mock_generate_answer(question, retrieved_chunks):
        return {
            "answer": "FATF recommends customer due diligence.",
            "sources": [
                {"source": "fatf_recommendations.pdf", "page_number": 15}
            ]
        }

    def mock_hybrid_search(**kwargs):
        return [{"text": "CDD guidance", "source": "fatf_recommendations.pdf"}]

    monkeypatch.setattr(main, "hybrid_search", mock_hybrid_search)
    monkeypatch.setattr(main, "generate_answer", mock_generate_answer)

    response = client.post(
        "/rag/ask",
        json={"question": "What is customer due diligence?", "limit": 5}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"]
    assert len(data["sources"]) == 1
    assert data["retrieved_chunks"] == 1


def test_rag_question_too_short():
    response = client.post(
        "/rag/ask",
        json={"question": "Hi"}
    )

    assert response.status_code == 422


def test_rag_invalid_limit():
    response = client.post(
        "/rag/ask",
        json={"question": "Explain FATF recommendations", "limit": 20}
    )

    assert response.status_code == 422



def test_csv_prediction_success(monkeypatch):

    def mock_prepare(df):
        return df

    def mock_predict(transactions):
        return [
            {
                "prediction": "not_suspicious",
                "probability": 0.006,
                "threshold": 0.4
            }
            for _ in transactions
        ]

    monkeypatch.setattr(
        main,
        "prepare_inference_features",
        mock_prepare
    )

    monkeypatch.setattr(
        main,
        "predict_transactions",
        mock_predict
    )

    csv_content = (
        "timestamp,from_bank,from_country,to_bank,to_country,"
        "receiving_currency,payment_currency,payment_format,"
        "amount_received,amount_paid\n"
        "2022-09-01,Test Bank,US,Test Bank,US,"
        "SAR,SAR,Reinvestment,4945.89,4945.89\n"
    )

    response = client.post(
        "/predict/csv",
        files={
            "file": (
                "transactions.csv",
                BytesIO(csv_content.encode()),
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["total_transactions"] == 1


def test_csv_invalid_extension():

    response = client.post(
        "/predict/csv",
        files={
            "file": (
                "transactions.txt",
                b"some content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_csv_malformed_data(monkeypatch):

    def mock_prepare(df):
        raise ValueError("Invalid transaction columns")

    monkeypatch.setattr(
        main,
        "prepare_inference_features",
        mock_prepare
    )

    response = client.post(
        "/predict/csv",
        files={
            "file": (
                "transactions.csv",
                b"invalid,data\n1,2\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 422


def test_evaluation_success(monkeypatch):

    async def mock_run_evaluation(**kwargs):
        return {
            "summary": {
                "average_recall_at_5": 1.0,
                "average_faithfulness": 0.95,
                "average_answer_relevance": 0.98,
                "retrieval_questions": 4,
                "answer_questions": 3
            },
            "retrieval_results": [],
            "answer_results": []
        }

    monkeypatch.setattr(
        main,
        "run_evaluation",
        mock_run_evaluation
    )

    app.state.bm25 = object()
    app.state.all_chunks = []
    app.state.qdrant_client = object()

    response = client.post("/evaluation/run")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["results"]["summary"]["average_recall_at_5"] == 1.0


def test_evaluation_failure(monkeypatch):

    async def mock_run_evaluation(**kwargs):
        raise RuntimeError("Test evaluation failure")

    monkeypatch.setattr(
        main,
        "run_evaluation",
        mock_run_evaluation
    )

    app.state.bm25 = object()
    app.state.all_chunks = []
    app.state.qdrant_client = object()

    response = client.post("/evaluation/run")

    assert response.status_code == 500
    assert response.json()["detail"] == "Evaluation could not be completed."
