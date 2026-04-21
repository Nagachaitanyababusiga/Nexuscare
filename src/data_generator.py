import pandas as pd
import numpy as np
import os

def generate_patient_data(filename="data/patient_vitals.csv"):
    np.random.seed(42)
    n_patients = 500
    
    # Generate synthetic patient vitals
    df = pd.DataFrame({
        'PatientID': range(1, n_patients + 1),
        'Age': np.random.randint(20, 90, size=n_patients),
        'SystolicBP': np.random.randint(90, 180, size=n_patients),
        'HeartRate': np.random.randint(60, 120, size=n_patients),
        'SpO2': np.random.uniform(88, 100, size=n_patients),
        'DiabetesHistory': np.random.choice([0, 1], size=n_patients)
    })
    
    # Logic for HighRisk (Outcome variable)
    # High BP + low SpO2 + Age increases risk
    risk_score = (df['SystolicBP'] > 140).astype(int) + (df['SpO2'] < 94).astype(int) + (df['Age'] > 70).astype(int)
    df['HighRisk'] = (risk_score >= 2).astype(int)
    
    df.bfill(inplace=True)
    df.to_csv(filename, index=False)
    print(f"Generated patient data: {filename}")

def generate_medical_abstracts():
    abstracts = [
        "Clinical Trial A: New hypertension management protocol shows 15% reduction in cardiovascular events for patients over 70.",
        "Study B: Correlation between low SpO2 levels and prolonged recovery in diabetic patients with respiratory distress.",
        "Guidelines C: Recommended daily monitoring of Systolic BP for individuals with secondary complications of type 2 diabetes.",
        "Emergency Protocol D: Immediate intervention required when SpO2 drops below 92% in geriatric populations.",
        "Review E: The impact of age-related hypertension on acute heart failure risk in clinical settings."
    ]
    
    path = "data/abstracts.txt"
    with open(path, "w") as f:
        for abstract in abstracts:
            f.write(abstract + "\n")
    print(f"Generated abstracts: {path}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    generate_patient_data()
    generate_medical_abstracts()
