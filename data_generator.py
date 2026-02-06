import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


def generate_synthetic_data(n_records=300):
    """Generate synthetic cybercrime and event data"""

    cities = ['Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Chennai',
              'Hyderabad', 'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow']

    categories = ['fraud', 'protest', 'scam', 'violence']
    victim_types = ['general', 'elderly', 'student']

    # Fraud/scam templates for coordination detection
    fraud_templates = [
        "Earn ₹50,000 daily from home! WhatsApp {} for details",
        "Government subsidy scheme! Send ₹5000 to {} to claim ₹2 lakhs",
        "Your KYC will expire! Update immediately at {} or account blocked",
        "You've won a lottery! Pay ₹10,000 processing fee to {}",
        "Investment opportunity! Double your money in 30 days. Contact {}"
    ]

    protest_templates = [
        "Protest march at {} on {}. Join us for justice!",
        "Rally against government policies at {}. Everyone welcome!",
        "Gathering at {} to demand action. Share widely!",
        "Demonstration planned for {}. Peaceful assembly.",
        "March from {} to {} demanding change."
    ]

    violence_templates = [
        "Tensions rising in {}. Reports of clashes.",
        "Unrest reported near {}. Situation developing.",
        "Conflict escalating in {} area. Authorities alerted.",
        "Violence feared at {} following dispute.",
        "Security concerns raised for event at {}."
    ]

    records = []
    base_time = datetime.now() - timedelta(days=7)

    # Create coordinated clusters
    n_clusters = 15
    for cluster_id in range(n_clusters):
        cluster_size = random.randint(3, 25)
        cluster_category = random.choice(categories)
        cluster_city = random.choice(cities)
        cluster_time = base_time + timedelta(hours=random.randint(0, 168))

        if cluster_category in ['fraud', 'scam']:
            template = random.choice(fraud_templates)
            base_text = template.format(random.choice(['9876543210', 'bit.ly/xyz', 'telegram.me/group']))
        elif cluster_category == 'protest':
            template = random.choice(protest_templates)
            base_text = template.format(cluster_city, (cluster_time + timedelta(days=2)).strftime('%Y-%m-%d'))
        else:
            template = random.choice(violence_templates)
            base_text = template.format(cluster_city)

        # Generate cluster members (coordinated posts)
        for i in range(cluster_size):
            # Add slight variations
            text = base_text
            if random.random() > 0.3:
                variations = [' ', '!!', '...', ' Please share.', ' Urgent!']
                text = text + random.choice(variations)

            timestamp = cluster_time + timedelta(minutes=random.randint(0, 40))

            records.append({
                'event_id': f'EVT_{len(records) + 1:04d}',
                'timestamp': timestamp,
                'city': cluster_city,
                'text_content': text,
                'category': cluster_category,
                'estimated_financial_loss': random.randint(5000, 5000000) if cluster_category in ['fraud',
                                                                                                  'scam'] else 0,
                'victim_type': random.choice(victim_types),
                'media_present': random.choice([True, False]),
                'sentiment_score': random.uniform(-0.8, -0.2) if cluster_category in ['violence',
                                                                                      'fraud'] else random.uniform(-0.3,
                                                                                                                   0.3),
                'cluster_id': cluster_id
            })

    # Add random individual events
    while len(records) < n_records:
        category = random.choice(categories)
        city = random.choice(cities)
        timestamp = base_time + timedelta(hours=random.randint(0, 168))

        generic_texts = [
            f"Incident reported in {city}",
            f"Complaint filed regarding {category} in {city}",
            f"Alert: {category} activity detected in {city}",
            f"Investigation ongoing for {category} case in {city}"
        ]

        records.append({
            'event_id': f'EVT_{len(records) + 1:04d}',
            'timestamp': timestamp,
            'city': city,
            'text_content': random.choice(generic_texts),
            'category': category,
            'estimated_financial_loss': random.randint(1000, 1000000) if category in ['fraud', 'scam'] else 0,
            'victim_type': random.choice(victim_types),
            'media_present': random.choice([True, False]),
            'sentiment_score': random.uniform(-1.0, 0.5),
            'cluster_id': -1  # Not part of coordinated cluster
        })

    df = pd.DataFrame(records)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv('synthetic_data.csv', index=False)
    print(f"Generated {len(df)} records")
    print(df.head())