
import pandas as pd
import numpy as np

from backend.app.ml.model_loader import load_model

from backend.app.ml.preprocessing import (
    categorical_features,
    numerical_features,
    boolean_features,
)




# Combine all features expected by our model
REQUIRED_FEATURES = (
    categorical_features
    + numerical_features
    + boolean_features
)


def _validate_transaction(transaction):
    """
    Validate one transaction and return its required features.
    """

    # Check that the input is a dictionary
    if not isinstance(transaction, dict):
        raise ValueError("Transaction must be a dictionary.")

    # Check for missing features
    missing_features = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in transaction
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Keep only the features required by our model
    validated_transaction = {
        feature: transaction[feature]
        for feature in REQUIRED_FEATURES
    }

    # Check for missing values
    transaction_df = pd.DataFrame([validated_transaction])

    if transaction_df.isnull().any().any():
        raise ValueError("Transaction contains missing values.")

    # Validate numerical features
    for feature in numerical_features:

        value = validated_transaction[feature]

        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"{feature} must be a number."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{feature} must be a finite number."
            )

    # Validate Boolean features
    for feature in boolean_features:

        if not isinstance(
            validated_transaction[feature], (bool, np.bool_)
        ):
            raise ValueError(
                f"{feature} must be True or False."
            )

    # Validate categorical features
    for feature in categorical_features:

        if not isinstance(validated_transaction[feature], str):
            raise ValueError(
                f"{feature} must be text."
            )

    return validated_transaction




def predict_transaction(transaction):
    """
    Predict whether one transaction is suspicious.
    """

    # Step 1: Validate the transaction
    validated_transaction = _validate_transaction(transaction)

    # Step 2: Convert it into a DataFrame
    transaction_df = pd.DataFrame([validated_transaction])

    # Step 3: Load the cached model
    model, threshold = load_model()

    # Step 4: Calculate laundering probability
    probability = model.predict_proba(transaction_df)[0][1]

    # Step 5: Apply the selected threshold
    prediction = probability >= threshold

    # Step 6: Return the result
    return {
        "prediction": (
            "suspicious" if prediction else "not_suspicious"
        ),
        "probability": round(float(probability), 4),
        "threshold": threshold,
    }

def predict_transactions(transactions):

    if not isinstance(transactions, list):
        raise ValueError("Transactions must be provided as a list.")

    if not transactions:
        raise ValueError("Transactions list cannot be empty.")

    validated_transactions = []

    for index, transaction in enumerate(transactions):
        try:
            validated_transactions.append(
                _validate_transaction(transaction)
            )
        except ValueError as error:
            raise ValueError(
                f"Invalid transaction at index {index}: {error}"
            ) from error

    batch_df = pd.DataFrame(
        validated_transactions,
        columns=REQUIRED_FEATURES
    )

    model, threshold = load_model()

    probabilities = model.predict_proba(batch_df)[:, 1]

    results = []

    for probability in probabilities:

        is_suspicious = probability >= threshold

        results.append({
            "prediction": (
                "suspicious" if is_suspicious else "not_suspicious"
            ),
            "probability": round(float(probability), 4),
            "threshold": threshold
        })

    return results

