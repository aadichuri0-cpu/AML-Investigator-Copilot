
from backend.app.agents.nodes import risk_analysis_node


def test_risk_analysis_node():
    transaction = {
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

    initial_state = {
        "transaction_id": "TXN-1001",
        "transaction_data": transaction,
        "risk_score": None,
        "risk_prediction": None,
        "risk_threshold": None,
        "retrieved_documents": [],
        "investigation_summary": None
    }

    # Runtime is not used by risk_analysis_node,
    # so we can pass None for this isolated unit test.
    result = risk_analysis_node(initial_state, None)

    assert "risk_score" in result
    assert "risk_prediction" in result
    assert "risk_threshold" in result

    assert isinstance(result["risk_score"], (int, float))
    assert isinstance(result["risk_prediction"], str)
    assert isinstance(result["risk_threshold"], (int, float))

    assert 0 <= result["risk_score"] <= 1

    print("Risk analysis node test passed!")
