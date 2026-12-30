# AthleteIQ: Injury Risk Predictor

A full-stack web app that predicts athlete injury risk using a trained Logistic Regression model.

## Tech Stack
- **Backend**: FastAPI (Python)
- **Frontend**: HTML + CSS + Vanilla JS
- **Model**: Logistic Regression (scikit-learn, 16 features)

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your model
Make sure `injury_model.pkl` is in the same directory as `main.py`.

### 3. Run the server
```bash
uvicorn main:app --reload --port 8000
```

### 4. Open in browser
```
http://localhost:8000
```

## API Endpoints

### POST `/predict`
Send athlete data, get injury risk prediction.

**Request body:**
```json
{
  "Age": 21,
  "Height_cm": 181,
  "Weight_kg": 77,
  "Training_Intensity": 5,
  "Training_Hours_Per_Week": 11,
  "Recovery_Days_Per_Week": 2,
  "Match_Count_Per_Week": 2,
  "Rest_Between_Events_Days": 2,
  "Fatigue_Score": 6,
  "Performance_Score": 74,
  "Team_Contribution_Score": 73,
  "Load_Balance_Score": 88,
  "ACL_Risk_Score": 60,
  "Gender": "Female",
  "Position": "Other"
}
```

**Response:**
```json
{
  "risk_level": "Moderate",
  "risk_pct": 42.5,
  "color": "amber",
  "advice": "Some risk indicators elevated. Consider adding 1 extra recovery day, reducing match load, and reviewing fatigue and ACL scores.",
  "top_factors": [
    {
      "feature": "ACL Risk Score",
      "contribution": 0.269,
      "direction": "risk"
    },
    "..."
  ],
  "prediction": 0
}
```

### GET `/health`
Health check endpoint.

## Model features

The app accepts only the ranges found in the training data. Values outside them get an error, because the model has never seen them.

| Feature | Accepted range |
|---|---|
| Age | 18 to 24 |
| Height_cm | 160 to 200 |
| Weight_kg | 55 to 100 |
| Training_Intensity | 1 to 9 |
| Training_Hours_Per_Week | 5 to 20 |
| Recovery_Days_Per_Week | 1 to 3 |
| Match_Count_Per_Week | 1 to 4 |
| Rest_Between_Events_Days | 1 to 3 |
| Fatigue_Score | 1 to 9 |
| Performance_Score | 50 to 100 |
| Team_Contribution_Score | 50 to 100 |
| Load_Balance_Score | 60 to 100 (higher is safer) |
| ACL_Risk_Score | 0 to 100 |
| Gender | Male or Female |
| Position | Forward, Guard or Other |

## Scaling

The model was trained on scaled numbers, so `main.py` scales each input the same way before predicting. The averages and deviations come from the course notebook.

## What the score means

The model gives injured athletes extra weight in training because only 7% of the 200 athletes were injured. Use the score as a rough way to compare athletes. It is not the chance that someone gets hurt.

## Tests

```bash
pip install pytest httpx
pytest
```
