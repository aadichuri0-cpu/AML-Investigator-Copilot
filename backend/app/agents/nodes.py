import pandas as pd

from backend.app.agents.state import InvestigationState
from langgraph.runtime import Runtime
from backend.app.agents.context import InvestigationContext
from backend.app.ml.predict import predict_transaction
from backend.app.rag.hybrid_search import hybrid_search
from backend.app.services.feature_engineering import (
    prepare_inference_features
)
from backend.app.rag.generator import generate_investigation_report

def risk_analysis_node(
    state: InvestigationState,
    runtime: Runtime[InvestigationContext]
) -> dict:
    """
    Analyse a raw transaction using the existing ML pipeline.
    """

    # Step 1: Get raw transaction data from State
    transaction = state["transaction_data"]

    # Step 2: Convert the dictionary into a DataFrame
    transaction_df = pd.DataFrame([transaction])

    # Step 3: Generate the required ML features
    processed_transaction = prepare_inference_features(
        transaction_df
    )

    # Step 4: Convert the processed row back into a dictionary
    transaction_features = processed_transaction.iloc[0].to_dict()

    # Step 5: Call the existing ML prediction function
    prediction = predict_transaction(transaction_features)

    # Step 6: Return updates to Investigation State
    return {
        "risk_score": prediction["probability"],
        "risk_prediction": prediction["prediction"],
        "risk_threshold": prediction["threshold"]
    }

def regulatory_research_node(
    state: InvestigationState,
    runtime: Runtime[InvestigationContext]
) -> dict:
    """
    Retrieve relevant AML regulatory guidance
    using the existing hybrid RAG pipeline.
    """

    # Step 1: Get transaction information
    transaction = state["transaction_data"]

    payment_format = transaction.get(
        "payment_format",
        "financial transaction"
    )

    # Step 2: Construct a regulatory research question
    question = (
        f"What FATF recommendations and guidance address "
        f"customer due diligence, ongoing monitoring, and "
        f"suspicious transaction reporting when reviewing "
        f"a {payment_format} transaction?"
    )

    # Step 3: Access shared application resources
    bm25 = runtime.context["bm25"]
    all_chunks = runtime.context["all_chunks"]
    qdrant_client = runtime.context["qdrant_client"]

    # Step 4: Perform hybrid retrieval
    retrieved_chunks = hybrid_search(
        question=question,
        bm25=bm25,
        all_chunks=all_chunks,
        limit=5,
        client=qdrant_client
    )

    # Step 5: Return retrieved documents to investigation state
    return {
        "retrieved_documents": retrieved_chunks
    }



async def investigation_report_node(
    state: InvestigationState
) -> dict:

    # 1. Collect the ML risk assessment
    risk_assessment = {
        "risk_score": state["risk_score"],
        "prediction": state["risk_prediction"],
        "threshold": state["risk_threshold"]
    }

    # 2. Generate the structured investigation report
    report = await generate_investigation_report(
        transaction_id=state["transaction_id"],
        transaction_data=state["transaction_data"],
        risk_assessment=risk_assessment,
        retrieved_chunks=state["retrieved_documents"]
    )

    # 3. Return the report to LangGraph
    return {
        "investigation_report": report,
        "investigation_summary": report["investigation_summary"]
    }