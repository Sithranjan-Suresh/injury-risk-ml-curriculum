from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np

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

# The model was trained on scaled numbers (Week 2's StandardScaler), but only the
# model was saved, not the scaler. These are the scaler's mean and standard deviation
# for each number, taken from df.describe() in the notebook. describe() divides by
# n - 1 and StandardScaler by n, so the deviations are adjusted for the 200 athletes.
N_ATHLETES = 200
SCALING = {
    "Age": (21.17, 2.002787),
    "Height_cm": (180.805, 11.529598),
    "Weight_kg": (77.475, 12.440789),
    "Training_Intensity": (5.105, 2.49904),
    "Training_Hours_Per_Week": (11.315, 4.438952),
    "Recovery_Days_Per_Week": (1.985, 0.811212),
    "Match_Count_Per_Week": (2.385, 1.154748),
    "Rest_Between_Events_Days": (1.975, 0.817137),
    "Fatigue_Score": (4.92, 2.560543),
    "Performance_Score": (74.465, 14.636939),
    "Team_Contribution_Score": (72.63, 14.432762),
    "Load_Balance_Score": (93.395, 8.660485),
    "ACL_Risk_Score": (46.47, 18.943956),
}


def scale(name: str, value: float) -> float:
    mean, sample_std = SCALING[name]
    return (value - mean) / (sample_std * ((N_ATHLETES - 1) / N_ATHLETES) ** 0.5)


# The limits are the lowest and highest values in the training data, rounded out a
# little. The model has never seen anything outside them, so it can't judge it.
class AthleteInput(BaseModel):
    Age: float = Field(ge=18, le=24)
    Height_cm: float = Field(ge=160, le=200)
    Weight_kg: float = Field(ge=55, le=100)
    Training_Intensity: float = Field(ge=1, le=9)
    Training_Hours_Per_Week: float = Field(ge=5, le=20)
    Recovery_Days_Per_Week: float = Field(ge=1, le=3)
    Match_Count_Per_Week: float = Field(ge=1, le=4)
    Rest_Between_Events_Days: float = Field(ge=1, le=3)
    Fatigue_Score: float = Field(ge=1, le=9)
    Performance_Score: float = Field(ge=50, le=100)
    Team_Contribution_Score: float = Field(ge=50, le=100)
    Load_Balance_Score: float = Field(ge=60, le=100)
    ACL_Risk_Score: float = Field(ge=0, le=100)
    Gender: str                     # "Male" or "Female"
    Position: str                   # "Forward", "Guard", or "Other"

@app.post("/predict")
def predict(athlete: AthleteInput):
    gender_male = 1 if athlete.Gender == "Male" else 0
    position_forward = 1 if athlete.Position == "Forward" else 0
    position_guard = 1 if athlete.Position == "Guard" else 0

    scaled = [scale(name, getattr(athlete, name)) for name in SCALING]
    X = np.array([scaled + [gender_male, position_forward, position_guard]])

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
