
import streamlit as st
import requests

st.set_page_config(
    page_title="Investigation Workspace",
    page_icon="🔍",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/investigate"

st.title("🔍 Investigation Workspace")
st.caption("Submit transactions and generate AI-assisted AML investigation reports.")

st.divider()

st.subheader("Transaction Information")

with st.form("investigation_form"):

    col1, col2 = st.columns(2)

    with col1:
        timestamp = st.text_input(
            "Transaction Timestamp",
            value="2022-09-01 00:21:00"
        )

        from_bank = st.text_input(
            "Sending Bank",
            value="Saudi Arabia Bank #4"
        )

        from_country = st.text_input(
            "Sending Country",
            value="US"
        )

        payment_currency = st.text_input(
            "Payment Currency",
            value="SAR"
        )

        amount_paid = st.number_input(
            "Amount Paid",
            min_value=0.0,
            value=4945.89
        )

    with col2:
        to_bank = st.text_input(
            "Receiving Bank",
            value="Saudi Arabia Bank #4"
        )

        to_country = st.text_input(
            "Receiving Country",
            value="US"
        )

        receiving_currency = st.text_input(
            "Receiving Currency",
            value="SAR"
        )

        payment_format = st.text_input(
            "Payment Format",
            value="Reinvestment"
        )

        amount_received = st.number_input(
            "Amount Received",
            min_value=0.0,
            value=4945.89
        )

    submitted = st.form_submit_button(
        "Run AML Investigation",
        type="primary",
        use_container_width=True
    )


if submitted:

    transaction = {
        "timestamp": timestamp,
        "from_bank": from_bank,
        "from_country": from_country,
        "to_bank": to_bank,
        "to_country": to_country,
        "receiving_currency": receiving_currency,
        "payment_currency": payment_currency,
        "payment_format": payment_format,
        "amount_received": amount_received,
        "amount_paid": amount_paid
    }

    try:
        with st.spinner("Investigating transaction..."):

            response = requests.post(
                API_URL,
                json=transaction,
                timeout=180
            )

            response.raise_for_status()
            result = response.json()

        st.success("Investigation completed successfully!")

        st.divider()

        st.subheader("Risk Assessment")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Risk Score",
            f"{result['risk_score']:.4f}"
        )

        prediction = result["risk_prediction"].replace("_", " ").title()

        col2.metric(
            "Prediction",
            prediction
        )

        col3.metric(
            "Decision Threshold",
            result["risk_threshold"]
        )

        st.divider()

        st.subheader("Investigation Summary")

        st.write(result["investigation_summary"])

        report = result["investigation_report"]

        st.divider()
        st.subheader("Structured Investigation Report")

        for section, content in report.items():

            if section == "sources":
                continue

            with st.expander(section.replace("_", " ").title(), expanded=True):
                if isinstance(content, list):
                    for item in content:
                        st.markdown(f"- {item}")
                else:
                    st.write(content)

        st.divider()
        st.subheader("Regulatory Evidence")

        for source in report.get("sources", []):
            st.markdown(
                f"**{source['source']} — Page {source['page_number']}**"
            )
            st.caption(f"Source ID: {source['source_id']}")

    except requests.exceptions.RequestException as error:
        st.error(f"Could not complete investigation: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"Unexpected API response: {error}")
