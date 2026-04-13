# AthleteIQ — Injury Risk Predictor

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
  "Age": 22,
  "Height_cm": 185,
  "Weight_kg": 80,
  "Training_Intensity": 7,
  "Training_Hours_Per_Week": 18,
  "Recovery_Days_Per_Week": 2,
  "Match_Count_Per_Week": 3,
  "Rest_Between_Events_Days": 1,
  "Fatigue_Score": 7,
  "Performance_Score": 6,
  "Team_Contribution_Score": 7,
  "Load_Balance_Score": 4,
  "ACL_Risk_Score": 5,
  "Gender": "Male",
  "Position": "Guard"
}
```

**Response:**
```json
{
  "risk_level": "High",
  "risk_pct": 85.3,
  "color": "red",
  "advice": "...",
  "top_factors": [...],
  "prediction": 1
}
```

### GET `/health`
Health check endpoint.

## Model Features
| Feature | Description |
|---|---|
| Age | Athlete age |
| Height_cm | Height in centimeters |
| Weight_kg | Weight in kilograms |
| Training_Intensity | Scale 1–10 |
| Training_Hours_Per_Week | Weekly training hours |
| Recovery_Days_Per_Week | Days dedicated to recovery |
| Match_Count_Per_Week | Games/matches per week |
| Rest_Between_Events_Days | Rest days between events |
| Fatigue_Score | Self-reported fatigue (1–10) |
| Performance_Score | Performance rating (1–10) |
| Team_Contribution_Score | Team contribution (1–10) |
| Load_Balance_Score | Load balance rating (1–10) |
| ACL_Risk_Score | ACL injury risk indicator (1–10) |
| Gender | Male / Female (encoded) |
| Position | Forward / Guard / Other (encoded) |
