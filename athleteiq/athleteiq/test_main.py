import pytest
from fastapi.testclient import TestClient

from main import SCALING, app, model, scale

client = TestClient(app)

AVERAGE = {name: round(mean) for name, (mean, _) in SCALING.items()}
AVERAGE |= {"Gender": "Female", "Position": "Other"}

# The two athletes from the Week 4 notebook.
LOW = {
    "Age": 20, "Height_cm": 180, "Weight_kg": 75, "Training_Intensity": 5,
    "Training_Hours_Per_Week": 8, "Recovery_Days_Per_Week": 3, "Match_Count_Per_Week": 1,
    "Rest_Between_Events_Days": 2, "Fatigue_Score": 3, "Performance_Score": 85,
    "Team_Contribution_Score": 80, "Load_Balance_Score": 80, "ACL_Risk_Score": 50,
}
HIGH = {
    "Age": 24, "Height_cm": 185, "Weight_kg": 85, "Training_Intensity": 9,
    "Training_Hours_Per_Week": 18, "Recovery_Days_Per_Week": 1, "Match_Count_Per_Week": 4,
    "Rest_Between_Events_Days": 1, "Fatigue_Score": 9, "Performance_Score": 70,
    "Team_Contribution_Score": 60, "Load_Balance_Score": 40, "ACL_Risk_Score": 80,
}


@pytest.mark.parametrize("athlete, expected", [(LOW, 0.3419192976), (HIGH, 0.9285778148)])
def test_scaling_reproduces_the_notebook(athlete, expected):
    row = [scale(name, athlete[name]) for name in SCALING] + [0, 0, 0]
    assert model.predict_proba([row])[0][1] == pytest.approx(expected, abs=1e-5)


def predict(**changes):
    response = client.post("/predict", json=AVERAGE | changes)
    assert response.status_code == 200
    return response.json()


def test_risk_goes_from_low_to_high():
    safe = predict(ACL_Risk_Score=10, Load_Balance_Score=100, Fatigue_Score=1, Recovery_Days_Per_Week=3)
    risky = predict(ACL_Risk_Score=85, Load_Balance_Score=70, Fatigue_Score=9, Recovery_Days_Per_Week=1)
    assert (safe["risk_level"], risky["risk_level"]) == ("Low", "High")
    assert safe["risk_pct"] < predict()["risk_pct"] < risky["risk_pct"]


def test_values_the_model_never_saw_are_refused():
    assert client.post("/predict", json=AVERAGE | {"Load_Balance_Score": 4}).status_code == 422
