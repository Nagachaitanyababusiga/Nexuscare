import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class RiskEngine:
    def __init__(self, data_path):
        self.df = pd.read_csv(data_path)
        self.model = self.train_risk_model()

    def train_risk_model(self):
        X = self.df.drop(['PatientID', 'HighRisk'], axis=1)
        y = self.df['HighRisk']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 16-18 LPA depth: Using proper scaling and balanced weights
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
        ])
        
        pipeline.fit(X_train, y_train)
        return pipeline

    def predict_risk(self, patient_vitals):
        # patient_vitals should be a dict or dataframe row
        vitals_df = pd.DataFrame([patient_vitals])
        risk_prob = self.model.predict_proba(vitals_df)[0][1]
        risk_class = self.model.predict(vitals_df)[0]
        return risk_class, risk_prob
