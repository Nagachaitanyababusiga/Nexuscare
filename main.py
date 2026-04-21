from src.data_generator import generate_patient_data, generate_medical_abstracts
from src.risk_engine import RiskEngine
from src.medical_rag import MedicalRAGEngine
import os

def main():
    print("--- NexusCare: Predictive Patient Analytics Demo ---")
    
    # Setup data
    if not os.path.exists("data/patient_vitals.csv"):
        generate_patient_data()
        generate_medical_abstracts()

    # Initialize Engines
    risk_engine = RiskEngine("data/patient_vitals.csv")
    rag_engine = MedicalRAGEngine("data/abstracts.txt")

    # Simulate a new patient case
    sample_patient = {
        'Age': 75,
        'SystolicBP': 155,
        'HeartRate': 88,
        'SpO2': 91.5,
        'DiabetesHistory': 1
    }

    print(f"\n[PATIENT VITALS]")
    for k, v in sample_patient.items():
        print(f"{k}: {v}")

    # 1. Prediction
    risk_class, risk_prob = risk_engine.predict_risk(sample_patient)
    
    # 2. RAG Evidence
    evidence = rag_engine.get_evidence(sample_patient)

    print(f"\n[AI DIAGNOSTIC SIGNAL]")
    status = "HIGH RISK" if risk_class == 1 else "LOW RISK"
    print(f"Risk Classification: {status} (Probability: {risk_prob:.2f})")
    
    print(f"\n[CLINICAL EVIDENCE (RAG)]")
    print(f"Retrieved Medical Abstract: \"{evidence}\"")
    
    print("\n--- Clinical Action Item ---")
    if risk_class == 1:
        print("Recommendation: Immediate specialist consult and BP stabilization required.")
    else:
        print("Recommendation: Routine monitoring recommended.")

if __name__ == "__main__":
    main()
