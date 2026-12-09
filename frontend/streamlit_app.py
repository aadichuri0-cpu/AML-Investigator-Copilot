
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AML Investigator Copilot",
    page_icon="🛡️",
    layout="wide"
)

# ----------------------------------
# Sidebar
# ----------------------------------

st.sidebar.title("🛡️ AML Copilot")
st.sidebar.caption("Financial Crime Investigation Platform")

st.sidebar.success("System Status: Operational")

st.title("🛡️ AML Investigator Copilot")

st.caption(
    "AI-assisted financial crime investigation and risk intelligence platform"
)

st.divider()

# ----------------------------------
# Retrieve shared session data
# ----------------------------------

display_df = st.session_state.get("display_df")
investigation = st.session_state.get("investigation_result")

# ----------------------------------
# Calculate dashboard metrics
# ----------------------------------

if display_df is not None:

    total_transactions = len(display_df)

    suspicious_transactions = int(
        (display_df["prediction"] == "suspicious").sum()
    )

    non_suspicious = total_transactions - suspicious_transactions

    suspicious_rate = (
        suspicious_transactions / total_transactions * 100
        if total_transactions else 0
    )

else:
    total_transactions = 0
    suspicious_transactions = 0
    non_suspicious = 0
    suspicious_rate = 0

total_investigations = (
    1 if investigation is not None else 0
)

pending_reviews = total_investigations

# ----------------------------------
# KPI Cards
# ----------------------------------

st.subheader("Investigation Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Transactions",
    f"{total_transactions:,}"
)

col2.metric(
    "Suspicious Transactions",
    f"{suspicious_transactions:,}"
)

col3.metric(
    "Suspicious Rate",
    f"{suspicious_rate:.2f}%"
)

col4.metric(
    "Investigations",
    total_investigations
)

st.divider()

# ----------------------------------
# Risk Distribution
# ----------------------------------

st.subheader("Transaction Risk Distribution")

if display_df is not None and total_transactions > 0:

    risk_data = pd.DataFrame({
        "Risk Category": ["Suspicious", "Not Suspicious"],
        "Transactions": [
            suspicious_transactions,
            non_suspicious
        ]
    })

    left, right = st.columns([2, 1])

    with left:
        st.bar_chart(
            risk_data.set_index("Risk Category")
        )

    with right:
        st.metric(
            "Pending Reviews",
            pending_reviews
        )

        st.metric(
            "Not Suspicious",
            f"{non_suspicious:,}"
        )

else:
    st.info(
        "No transaction data available. "
        "Upload and analyse a CSV in Transaction Explorer."
    )

st.divider()

# ----------------------------------
# Recent Investigation
# ----------------------------------

st.subheader("Recent Investigation Activity")

if investigation is not None:

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Transaction ID**")
        st.write(investigation["transaction_id"])

        st.write("**Prediction**")
        st.write(
            investigation["risk_prediction"].replace("_", " ").title()
        )

    with col2:
        st.write("**Risk Score**")
        st.write(f"{investigation['risk_score']:.4f}")

        st.write("**Risk Threshold**")
        st.write(investigation["risk_threshold"])

    with st.expander("View Investigation Summary"):
        st.write(investigation["investigation_summary"])

else:
    st.info(
        "No investigation history available yet. "
        "Select a transaction in the Transaction Explorer "
        "or use the Investigation Workspace."
    )

st.divider()

# ----------------------------------
# System Components
# ----------------------------------

st.subheader("AI System Components")

col1, col2, col3, col4 = st.columns(4)

col1.success("ML Risk Prediction")
col2.success("Hybrid RAG Retrieval")
col3.success("LangGraph Orchestration")
col4.success("Gemini Report Generation")

st.divider()

st.caption(
    "AML Investigator Copilot | AI-assisted decision support. "
    "Model predictions are indicators, not proof of money laundering. "
    "Final decisions remain with human investigators."
)
