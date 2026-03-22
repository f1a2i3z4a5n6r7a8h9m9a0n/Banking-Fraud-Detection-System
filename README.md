# Company Bankruptcy Risk Modeling API

## Overview
This project implements a machine learning API for bankruptcy risk modeling. The system accepts company financial indicators as input, processes them using a trained Logistic Regression model, and returns a prediction of whether the company is likely to be bankrupt along with a confidence score.

## Prediction Task
This project addresses the Risk Modeling task using `predict_proba`, as required in the assignment.

## Dataset
The model was trained using the Company Bankruptcy Prediction dataset.

- Rows: 6819
- Columns: 96
- Target variable: `Bankrupt?`
- Feature count used by the API: 95

The dataset contains company financial ratio features used to classify whether a company is bankrupt or not bankrupt.

## Users
### 1. Financial Analysts
Use the API to assess company bankruptcy risk based on financial indicators.

### 2. Risk Officers
Use the API to support internal risk analysis and decision-making.

### 3. System Administrators
Monitor API health, model version, and deployment status.

## Expected Usage
- Expected daily requests: 500–1000
- Response style: real-time prediction
- Input format: JSON
- Output format: JSON

## Model Selection
The model used is Logistic Regression.

Reason for selection:
- suitable for binary classification
- fast and lightweight
- supports probability output through `predict_proba`
- easy to explain and deploy in an API setting

## Model Performance
The model was evaluated on a train/test split using the following metrics:

- F1 Score: [replace with your actual value]
- Precision: [replace with your actual value]
- Recall: [replace with your actual value]
- ROC-AUC: [replace with your actual value]
- Log Loss: [replace with your actual value]

These metrics were chosen because they are more appropriate than accuracy alone for risk modeling tasks.

## API Performance
Observed API performance during local testing:

- Average response time: approximately 50–150 ms per request
- Memory usage: approximately 100–150 MB during runtime
- Model load status: confirmed through `/api/v1/health`
- Feature count served by the model: 95

## Authentication
Protected endpoints use Bearer token authentication.

Token used for testing:
`mysecrettoken`

Swagger automatically sends:
`Authorization: Bearer mysecrettoken`

## API Endpoints

### GET `/`
Returns a simple message confirming that the API is running.

### GET `/api/v1/health`
Returns API health information.

Example response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "feature_count": 95
}
```

### GET `/api/v1/model-info`
Returns model metadata.

Example response:
```json
{
  "model_name": "bankruptcy-logistic-regression",
  "model_version": "1.0.0",
  "target_variable": "Bankrupt?",
  "feature_count": 95
}
```

### POST `/api/v1/predict`
Accepts a JSON object containing all 95 feature values and returns a bankruptcy prediction with confidence score.

Example response:
```json
{
  "prediction": "Bankrupt",
  "confidence_score": 0.5703,
  "model_version": "1.0.0",
  "timestamp": "2026-03-21T01:07:44.874856Z"
}
```

## Input Contract
The `/api/v1/predict` endpoint expects this structure:

```json
{
  "features": {
    "ROA(C) before interest and depreciation before interest": 0.370594257300249,
    "ROA(A) before interest and % after tax": 0.424389446140427,
    "ROA(B) before interest and depreciation after tax": 0.40574977247176
  }
}
```

In the real request, all 95 feature names must be included.

## Output Contract
The API returns:

- `prediction`: `"Bankrupt"` or `"Not Bankrupt"`
- `confidence_score`: model probability for the positive class
- `model_version`: active model version
- `timestamp`: UTC timestamp of prediction

## Project Structure
```text
project/
├── app/
│   └── main.py
├── models/
│   └── bankruptcy_model.pkl
├── data/
│   └── company_bankruptcy.csv
├── train_model.py
├── make_sample_payload.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Start the API
```bash
uvicorn app.main:app --reload
```

### 4. Open Swagger UI
`http://127.0.0.1:8000/docs`

### 5. Authorize in Swagger
Use:
`mysecrettoken`

## Deployment
The project includes a Dockerfile for containerization.

### Build Docker image
```bash
docker build -t bankruptcy-api .
```

### Run Docker container
```bash
docker run -p 8000:8000 bankruptcy-api
```

## Documentation and Demo Evidence
The following were tested successfully:
- Swagger docs page
- `/api/v1/health`
- `/api/v1/model-info`
- `/api/v1/predict`

## Notes
- The API uses 95 features from the bankruptcy dataset.
- The target variable is `Bankrupt?`
- The model artifact is stored in `models/bankruptcy_model.pkl`
