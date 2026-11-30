
# Day 6 – ML Inference Engineering and FastAPI Integration

## 1. Model Loading and Caching
- Implemented model caching using lru_cache.
- Reused the loaded Joblib model within the same Python process.
- Avoided repeated disk loading.

## 2. Individual Inference
- Implemented predict_transaction().
- Added input validation.
- Generated suspicious probabilities.
- Applied the selected threshold of 0.4.

## 3. Batch Inference
- Implemented predict_transactions().
- Processed multiple transactions in one model prediction call.
- Preserved transaction order.
- Verified batch and individual predictions match.

## 4. Input Validation
- Missing feature validation.
- Numerical type validation.
- Boolean validation.
- Finite numerical value validation.
- Empty batch validation.
- Invalid batch input validation.

## 5. Automated Testing
- Created tests/test_inference.py.
- Tested individual predictions.
- Tested batch predictions.
- Tested invalid inputs.
- All 10 tests passed.

## 6. Performance Benchmark

Dataset: 1,000 transactions
Benchmark runs: 5

| Metric | Individual | Batch |
|---|---:|---:|
| Average execution time | 4.1064 seconds | 0.2405 seconds |

- Batch speedup: 17.07x.
- Execution time reduction: 94.14%.
- Predictions matched across both methods.

## 7. FastAPI Integration

Implemented:
- GET /
- POST /predict
- POST /predict/batch
- POST /predict/csv

## 8. CSV Inference Pipeline
- Added prepare_inference_features().
- Accepted raw transaction CSV files.
- Generated transaction_day and is_cross_border.
- Prepared exactly 11 model features.
- Integrated CSV upload with batch inference.

## 9. Swagger Testing
- Tested health endpoint.
- Tested individual prediction.
- Tested batch prediction.
- Successfully uploaded and processed a 100-transaction CSV.

## 10. Outcome

The AML project now supports individual predictions, batch predictions and CSV-based inference through FastAPI.
