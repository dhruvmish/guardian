import pandas as pd
import numpy as np
from coordination import CoordinationDetector


class RiskEngine:
    def __init__(self):
        self.coordinator = CoordinationDetector()
        self.weights = {
            'severity': 0.25,
            'financial': 0.20,
            'vulnerability': 0.15,
            'coordination': 0.20,
            'escalation': 0.20
        }

        self.severity_map = {
            'violence': 1.0,
            'scam': 0.8,
            'fraud': 0.6,
            'protest': 0.4
        }

    def calculate_severity_score(self, category):
        """Calculate severity based on category"""
        return self.severity_map.get(category, 0.5)

    def calculate_financial_score(self, loss, max_loss=5000000):
        """Normalize financial impact"""
        return min(loss / max_loss, 1.0)

    def calculate_vulnerability_score(self, victim_type):
        """Score based on victim vulnerability"""
        vulnerability_map = {
            'elderly': 1.0,
            'student': 0.8,
            'general': 0.4
        }
        return vulnerability_map.get(victim_type, 0.4)

    def calculate_escalation_score(self, df, event_id, time_window_hours=24):
        """Detect if event is part of escalating pattern"""
        event = df[df['event_id'] == event_id].iloc[0]
        event_time = event['timestamp']
        event_category = event['category']
        event_city = event['city']

        # Count similar events in time window
        recent_mask = (df['timestamp'] >= event_time - pd.Timedelta(hours=time_window_hours)) & \
                      (df['timestamp'] <= event_time)
        recent_similar = df[recent_mask & (df['category'] == event_category) & (df['city'] == event_city)]

        # More recent similar events = higher escalation
        escalation_score = min(len(recent_similar) / 10.0, 1.0)

        return escalation_score

    def calculate_risk_scores(self, df):
        """Calculate comprehensive risk scores for all events"""
        # Compute embeddings and detect coordination
        self.coordinator.compute_embeddings(df['text_content'].tolist())
        similarity_clusters = self.coordinator.detect_similarity_clusters(df, threshold=0.75)
        temporal_clusters = self.coordinator.detect_temporal_clusters(df, time_window_minutes=15)

        all_clusters = similarity_clusters + temporal_clusters

        risk_data = []

        for idx, row in df.iterrows():
            event_id = row['event_id']

            # Calculate component scores
            severity_score = self.calculate_severity_score(row['category'])
            financial_score = self.calculate_financial_score(row['estimated_financial_loss'])
            vulnerability_score = self.calculate_vulnerability_score(row['victim_type'])
            coordination_score, cluster_size = self.coordinator.get_coordination_score(
                event_id, df, all_clusters
            )
            escalation_score = self.calculate_escalation_score(df, event_id)

            # Calculate final risk score
            final_risk = (
                    self.weights['severity'] * severity_score +
                    self.weights['financial'] * financial_score +
                    self.weights['vulnerability'] * vulnerability_score +
                    self.weights['coordination'] * coordination_score +
                    self.weights['escalation'] * escalation_score
            )

            # Classify risk level
            if final_risk >= 0.7:
                risk_level = 'HIGH'
            elif final_risk >= 0.4:
                risk_level = 'MEDIUM'
            else:
                risk_level = 'LOW'

            # Calculate confidence based on data completeness
            data_completeness = sum([
                1 if row['estimated_financial_loss'] > 0 else 0.5,
                1 if row['media_present'] else 0.7,
                1,  # Always have text
                1 if cluster_size > 0 else 0.6
            ]) / 4.0

            confidence = data_completeness * 0.6 + (coordination_score * 0.4)

            risk_data.append({
                'event_id': event_id,
                'risk_score': final_risk,
                'risk_level': risk_level,
                'severity_score': severity_score,
                'financial_score': financial_score,
                'vulnerability_score': vulnerability_score,
                'coordination_score': coordination_score,
                'escalation_score': escalation_score,
                'cluster_size': cluster_size,
                'confidence': confidence,
                'category': row['category'],
                'city': row['city'],
                'timestamp': row['timestamp'],
                'financial_loss': row['estimated_financial_loss'],
                'victim_type': row['victim_type']
            })

        risk_df = pd.DataFrame(risk_data)
        risk_df = risk_df.sort_values('risk_score', ascending=False).reset_index(drop=True)

        return risk_df, similarity_clusters, temporal_clusters

    def generate_justification(self, event_risk):
        """Generate human-readable justification"""
        reasons = []

        if event_risk['coordination_score'] > 0.5:
            reasons.append(f"{event_risk['cluster_size']} coordinated posts detected")

        if event_risk['financial_loss'] > 100000:
            reasons.append(f"₹{event_risk['financial_loss']:,.0f} financial exposure")

        if event_risk['victim_type'] in ['elderly', 'student']:
            reasons.append(f"vulnerable victims ({event_risk['victim_type']})")

        if event_risk['escalation_score'] > 0.6:
            reasons.append("part of escalating pattern")

        if event_risk['severity_score'] > 0.7:
            reasons.append(f"high-severity category ({event_risk['category']})")

        justification = f"Flagged {event_risk['risk_level']} due to: {', '.join(reasons)}."

        return justification