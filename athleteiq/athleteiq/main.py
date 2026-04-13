from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

app = FastAPI(title="AthleteIQ Injury Risk API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("injury_model.pkl")

FEATURES = [
    "Age", "Height_cm", "Weight_kg", "Training_Intensity",
    "Training_Hours_Per_Week", "Recovery_Days_Per_Week", "Match_Count_Per_Week",
    "Rest_Between_Events_Days", "Fatigue_Score", "Performance_Score",
    "Team_Contribution_Score", "Load_Balance_Score", "ACL_Risk_Score",
    "Gender_Male", "Position_Forward", "Position_Guard"
]

class AthleteInput(BaseModel):
    Age: float
    Height_cm: float
    Weight_kg: float
    Training_Intensity: float       # 1-10
    Training_Hours_Per_Week: float
    Recovery_Days_Per_Week: float
    Match_Count_Per_Week: float
    Rest_Between_Events_Days: float
    Fatigue_Score: float            # 1-10
    Performance_Score: float        # 1-10
    Team_Contribution_Score: float  # 1-10
    Load_Balance_Score: float       # 1-10
    ACL_Risk_Score: float           # 1-10
    Gender: str                     # "Male" or "Female"
    Position: str                   # "Forward", "Guard", or "Other"

@app.post("/predict")
def predict(athlete: AthleteInput):
    gender_male = 1 if athlete.Gender == "Male" else 0
    position_forward = 1 if athlete.Position == "Forward" else 0
    position_guard = 1 if athlete.Position == "Guard" else 0

    X = np.array([[
        athlete.Age, athlete.Height_cm, athlete.Weight_kg,
        athlete.Training_Intensity, athlete.Training_Hours_Per_Week,
        athlete.Recovery_Days_Per_Week, athlete.Match_Count_Per_Week,
        athlete.Rest_Between_Events_Days, athlete.Fatigue_Score,
        athlete.Performance_Score, athlete.Team_Contribution_Score,
        athlete.Load_Balance_Score, athlete.ACL_Risk_Score,
        gender_male, position_forward, position_guard
    ]])

    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    risk_pct = round(float(proba[1]) * 100, 1)

    if risk_pct < 35:
        level = "Low"
        color = "green"
        advice = "Athlete shows a healthy load-recovery balance. Maintain current training structure and monitor fatigue trends weekly."
    elif risk_pct < 65:
        level = "Moderate"
        color = "amber"
        advice = "Some risk indicators elevated. Consider adding 1 extra recovery day, reducing match load, and reviewing fatigue and ACL scores."
    else:
        level = "High"
        color = "red"
        advice = "High injury risk detected. Immediate reduction in training intensity recommended. Prioritize rest, physiotherapy review, and load management."

    top_factors = get_top_factors(X[0])

    return {
        "risk_level": level,
        "risk_pct": risk_pct,
        "color": color,
        "advice": advice,
        "top_factors": top_factors,
        "prediction": pred
    }

def get_top_factors(x):
    coef = model.coef_[0]
    contributions = []
    labels = {
        "Age": "Age", "Height_cm": "Height", "Weight_kg": "Weight",
        "Training_Intensity": "Training Intensity", "Training_Hours_Per_Week": "Training Hours/Week",
        "Recovery_Days_Per_Week": "Recovery Days/Week", "Match_Count_Per_Week": "Matches/Week",
        "Rest_Between_Events_Days": "Rest Between Events", "Fatigue_Score": "Fatigue Score",
        "Performance_Score": "Performance Score", "Team_Contribution_Score": "Team Contribution",
        "Load_Balance_Score": "Load Balance", "ACL_Risk_Score": "ACL Risk Score",
        "Gender_Male": "Gender (Male)", "Position_Forward": "Position (Forward)", "Position_Guard": "Position (Guard)"
    }
    for i, (feat, val, c) in enumerate(zip(FEATURES, x, coef)):
        contributions.append({
            "feature": labels[feat],
            "contribution": round(float(val * c), 3),
            "direction": "risk" if val * c > 0 else "protective"
        })
    contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return contributions[:5]

@app.get("/health")
def health():
    return {"status": "ok"}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
