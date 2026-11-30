from backend.app.ml.model_loader import load_model


def test_model_is_cached():
    load_model.cache_clear()

    model1, threshold1 = load_model()
    model2, threshold2 = load_model()

    assert model1 is model2
    assert threshold1 == threshold2
