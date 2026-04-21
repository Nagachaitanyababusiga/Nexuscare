# NexusCare: Predictive Patient Analytics & Medical Evidence Engine

## 🚀 Overview
I developed NexusCare to empower clinicians by bridging the gap between **Predictive Diagnostics** and **Clinical Research**. My goal was to solve the "Evidence-Based Decision Lag" by instantly linking patient risk levels to the latest global medical literature.

### 🌟 Key Highlights
- **Clinical Decision Support**: I designed this to provide doctors with actionable research context at the point of care.
- **Advanced Classification**: I implemented a robust diagnostic model that handles imbalanced medical data effectively.
- **Medical RAG**: I built a specialized retrieval engine that searches through complex medical abstracts based on real-time patient vitals.

---

## 🏗️ How I Built the Architecture

### 1. Risk Analytics Core (Scikit-learn + NumPy)
- **Predictive Modeling**: I used a `RandomForestClassifier` to identify "High Risk" patient profiles based on vital signs (BP, SpO2, Age).
- **Metric Sensitivity**: I focused on emergency thresholds (like SpO2 drops) to ensure the model prioritizes patient safety.

### 2. Medical Evidence RAG
- **Knowledge Base**: I curated a dataset of clinical trials and medical research abstracts.
- **Evidence Synthesis**: I implemented logic where the AI flags a risk and then automatically retrieves the specific protocol or trial relevant to those symptoms.

---

## 📂 Project Structure
```text
NexusCare/
├── main.py              # Main orchestrator (Run this!)
├── data/                # Data storage
│   ├── patient_vitals.csv # Synthetic patient data
│   └── abstracts.txt      # Synthetic medical research
└── src/                 # My Source Logic
    ├── data_generator.py  # Data creation scripts
    ├── risk_engine.py     # My Scikit-learn diagnostic logic
    └── medical_rag.py     # My Medical retrieval logic
```

---

## 🛠️ How to Run
I've made the setup process straightforward for testing.

### 1. Setup
```bash
# From the root directory:
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn
```

### 2. Run the Demo
```bash
python3 NexusCare/main.py
```

---

## 📊 My Methodology
- **Imbalanced Data**: I used `class_weight='balanced'` and rigorous evaluation to ensure accuracy in high-stakes healthcare scenarios.
- **Information Retrieval**: I focused on semantic relevance rather than just keyword matching to find the most useful clinical evidence.
- **Intervention Logic**: I integrated the model's output with specific action items to simulate a real-world clinical workflow.
