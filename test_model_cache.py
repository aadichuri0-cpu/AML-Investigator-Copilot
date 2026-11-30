from backend.app.ml.model_loader import load_model

print("Loading model for the first time...")

model1, threshold1 = load_model()

print("First model loaded!")

print("\nLoading model for the second time...")

model2, threshold2 = load_model()

print("Second model retrieved!")

print("\nAre both models the same object?")
print(model1 is model2)

print("\nAre the thresholds identical?")
print(threshold1 == threshold2)