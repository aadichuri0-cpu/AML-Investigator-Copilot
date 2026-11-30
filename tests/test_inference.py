
import pytest

from backend.app.ml.prepare_data import prepare_data
from backend.app.ml.predict import (
    predict_transaction,
    predict_transactions,
)


@pytest.fixture
def sample_transactions():
    X_train, X_test, y_train, y_test = prepare_data()

    return [
        X_train.iloc[i].to_dict()
        for i in range(3)
    ]


def test_single_prediction(sample_transactions):
    result = predict_transaction(sample_transactions[0])

    assert result["prediction"] in [
        "suspicious",
        "not_suspicious"
    ]
    assert 0 <= result["probability"] <= 1
    assert result["threshold"] == 0.4


def test_batch_prediction(sample_transactions):
    results = predict_transactions(sample_transactions)

    assert len(results) == 3

    for result in results:
        assert result["prediction"] in [
            "suspicious",
            "not_suspicious"
        ]
        assert 0 <= result["probability"] <= 1


def test_batch_matches_individual(sample_transactions):
    individual_results = [
        predict_transaction(transaction)
        for transaction in sample_transactions
    ]

    batch_results = predict_transactions(sample_transactions)

    assert individual_results == batch_results


def test_empty_batch():
    with pytest.raises(ValueError):
        predict_transactions([])


def test_wrong_batch_input():
    with pytest.raises(ValueError):
        predict_transactions("hello")


def test_missing_feature(sample_transactions):
    invalid_transaction = sample_transactions[1].copy()
    del invalid_transaction["amount_received"]

    with pytest.raises(ValueError, match="amount_received"):
        predict_transactions([
            sample_transactions[0],
            invalid_transaction
        ])


def test_invalid_numerical_value(sample_transactions):
    transaction = sample_transactions[0].copy()
    transaction["amount_received"] = "hello"

    with pytest.raises(ValueError, match="amount_received must be a number"):
        predict_transaction(transaction)


def test_invalid_boolean_value(sample_transactions):
    transaction = sample_transactions[0].copy()
    transaction["is_cross_border"] = "maybe"

    with pytest.raises(ValueError, match="is_cross_border must be True or False"):
        predict_transaction(transaction)


def test_non_finite_numerical_value(sample_transactions):
    transaction = sample_transactions[0].copy()
    transaction["amount_received"] = float("inf")

    with pytest.raises(ValueError, match="amount_received must be a finite number"):
        predict_transaction(transaction)

