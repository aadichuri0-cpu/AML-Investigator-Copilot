
import json
import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
import backend.app.main as main
from backend.app.database.connection import Base
from backend.app.database.models import Investigation


# Create isolated in-memory SQLite database
test_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine
)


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


INVESTIGATION_RESULT = {
    "transaction_id": "TXN-TEST123",
    "transaction_data": TRANSACTION,
    "risk_score": 0.85,
    "risk_prediction": "suspicious",
    "risk_threshold": 0.4,
    "investigation_summary": "Transaction requires further review.",
    "investigation_report": {
        "investigation_summary": "Transaction requires further review.",
        "risk_assessment": "Suspicious",
        "findings": ["Unusual transaction pattern"],
        "recommendations": ["Escalate for further review"]
    },
    "retrieved_documents": [
        {
            "source": "fatf_recommendations.pdf",
            "page_number": 15,
            "text": "Customer due diligence guidance."
        }
    ]
}


class MockGraph:
    async def ainvoke(self, state, context=None):
        return INVESTIGATION_RESULT



@pytest.fixture
def client(monkeypatch):

    from contextlib import asynccontextmanager

    Base.metadata.create_all(bind=test_engine)

    # Redirect database operations to isolated SQLite
    monkeypatch.setattr(
        main,
        "SessionLocal",
        TestingSessionLocal
    )

    # Replace production startup with lightweight test resources
    @asynccontextmanager
    async def test_lifespan(application):
        application.state.bm25 = object()
        application.state.all_chunks = []
        application.state.qdrant_client = object()
        application.state.investigation_graph = MockGraph()
        yield

    monkeypatch.setattr(
        app.router,
        "lifespan_context",
        test_lifespan
    )

    with TestClient(app) as test_client:
        yield test_client

    Base.metadata.drop_all(bind=test_engine)


def test_investigation_saved_to_database(client):

    response = client.post(
        "/investigate",
        json=TRANSACTION
    )

    assert response.status_code == 200

    data = response.json()

    assert data["transaction_id"] == "TXN-TEST123"
    assert data["risk_prediction"] == "suspicious"
    assert data["risk_score"] == 0.85

    # Verify that the investigation was saved
    db = TestingSessionLocal()

    try:
        saved = db.query(Investigation).filter_by(
            transaction_id="TXN-TEST123"
        ).first()

        assert saved is not None
        assert saved.review_status == "Pending"

        assert json.loads(
            saved.transaction_data
        ) == TRANSACTION

    finally:
        db.close()


def test_get_investigations(client):

    response = client.get("/investigations")

    assert response.status_code == 200
    assert response.json()["total"] == 0


def test_get_missing_investigation(client):

    response = client.get(
        "/investigations/DOES-NOT-EXIST"
    )

    assert response.status_code == 404


def test_invalid_review_status(client):

    response = client.patch(
        "/investigations/DOES-NOT-EXIST/review",
        json={
            "review_status": "Rejected",
            "review_notes": "Test"
        }
    )

    assert response.status_code == 422


def test_get_investigation_details(client):

    # Create the investigation first
    create_response = client.post(
        "/investigate",
        json=TRANSACTION
    )

    assert create_response.status_code == 200

    transaction_id = create_response.json()["transaction_id"]

    # Retrieve the saved investigation
    response = client.get(
        f"/investigations/{transaction_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["transaction_id"] == transaction_id
    assert data["risk_prediction"] == "suspicious"
    assert data["review_status"] == "Pending"


def test_update_investigation_review(client):

    # Create investigation
    client.post(
        "/investigate",
        json=TRANSACTION
    )

    response = client.patch(
        "/investigations/TXN-TEST123/review",
        json={
            "review_status": "Escalated",
            "review_notes": "Requires additional investigation."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["review_status"] == "Escalated"
    assert data["review_notes"] == "Requires additional investigation."
