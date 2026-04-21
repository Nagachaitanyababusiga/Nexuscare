from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class MedicalRAGEngine:
    def __init__(self, abstracts_path):
        with open(abstracts_path, 'r') as f:
            self.abstracts = f.readlines()
        
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.abstract_vectors = self.vectorizer.fit_transform(self.abstracts)

    def retrieve_research(self, patient_condition, top_k=1):
        query_vector = self.vectorizer.transform([patient_condition])
        similarities = cosine_similarity(query_vector, self.abstract_vectors).flatten()
        
        top_index = np.argmax(similarities)
        if similarities[top_index] > 0.1:
            return self.abstracts[top_index].strip()
        return "No specific medical research found for this profile."

    def get_evidence(self, vitals):
        # Create a clinical query based on vitals
        query = ""
        if vitals['SystolicBP'] > 140: query += "hypertension "
        if vitals['SpO2'] < 94: query += "low SpO2 "
        if vitals['Age'] > 70: query += "geriatric "
        
        return self.retrieve_research(query)
