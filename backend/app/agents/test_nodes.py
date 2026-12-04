from backend.app.agents.nodes import risk_analysis_node


# Sample raw transaction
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


# Initial Investigation State
initial_state = {
    "transaction_id": "TXN-1001",
    "transaction_data": transaction,
    "risk_score": None,
    "risk_prediction": None,
    "risk_threshold": None,
    "retrieved_documents": [],
    "investigation_summary": None
}


# Execute the risk analysis node
result = risk_analysis_node(initial_state)


print("\nRisk Analysis Results")
print("-" * 40)

print("Risk Score:", result["risk_score"])
print("Prediction:", result["risk_prediction"])
print("Threshold:", result["risk_threshold"])