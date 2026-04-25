import pandas as pd
import numpy as np
from pathlib import Path

def generate_health_data(n=5000, seed=42):
    np.random.seed(seed)

    age = np.random.normal(50, 15, n).clip(18, 90).astype(int)
    gender = np.random.choice(["Male", "Female"], n)
    bmi = np.random.normal(26, 5, n).clip(15, 50).round(1)

    systolic_bp = (110 + 0.5 * age + 3 * (bmi - 25) + np.random.normal(0, 10, n)).clip(80, 200).round(0)
    diastolic_bp = (systolic_bp * 0.6 + np.random.normal(0, 8, n)).clip(50, 130).round(0)
    heart_rate = np.random.normal(75, 12, n).clip(45, 130).round(0)
    glucose = (90 + 0.3 * age + 2 * (bmi - 25) + np.random.normal(0, 15, n)).clip(60, 300).round(1)
    cholesterol = (180 + 0.4 * age + 1.5 * (bmi - 25) + np.random.normal(0, 25, n)).clip(100, 400).round(1)

    
    smoking = np.random.choice([0, 1], n, p=[0.75, 0.25])
    exercise_hours = np.random.exponential(3, n).clip(0, 20).round(1)
    sleep_hours = np.random.normal(7, 1.2, n).clip(3, 12).round(1)
    stress_level = np.random.randint(1, 11, n)

    
    diabetes = ((glucose > 126) | (bmi > 35)).astype(int)
    hypertension = ((systolic_bp > 140) | (diastolic_bp > 90)).astype(int)
    family_history = np.random.choice([0, 1], n, p=[0.6, 0.4])

   
    risk_score = (
        0.3 * ((age - 18) / 72 * 100) +
        0.2 * ((bmi - 15) / 35 * 100) +
        0.15 * (systolic_bp - 80) / 120 * 100 +
        0.1 * (glucose - 60) / 240 * 100 +
        0.1 * smoking * 100 +
        0.05 * (10 - exercise_hours) / 10 * 100 +
        0.05 * stress_level / 10 * 100 +
        0.05 * family_history * 100
    ).clip(0, 100).round(1)

    risk_category = pd.cut(
        risk_score, bins=[0, 33, 66, 100],
        labels=["Low", "Medium", "High"]
    )

    df = pd.DataFrame({
        "patient_id": [f"P{str(i).zfill(5)}" for i in range(1, n+1)],
        "age": age, "gender": gender, "bmi": bmi,
        "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
        "heart_rate": heart_rate, "glucose": glucose,
        "cholesterol": cholesterol, "smoking": smoking,
        "exercise_hours_per_week": exercise_hours,
        "sleep_hours": sleep_hours, "stress_level": stress_level,
        "diabetes": diabetes, "hypertension": hypertension,
        "family_history": family_history,
        "risk_score": risk_score, "risk_category": risk_category
    })

    return df

if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)
    df = generate_health_data()
    df.to_csv(out / "health_data.csv", index=False)
    print(f"✅ Dataset generated: {len(df)} patients")
    print(df.describe().round(2))