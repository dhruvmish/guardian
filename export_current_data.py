"""
Export the exact dataset that the GUARDIAN app is currently using.
This generates the same data that's loaded when you run the app.
"""

import pandas as pd
import os
from data_generator import generate_synthetic_data
from risk_engine import RiskEngine

print("="*70)
print(" GUARDIAN DATA EXPORT TOOL")
print("="*70)

# Step 1: Check if synthetic_data.csv already exists (what app uses)
if os.path.exists('synthetic_data.csv'):
    print("\n✓ Found existing synthetic_data.csv (same data app uses)")
    df = pd.read_csv('synthetic_data.csv', parse_dates=['timestamp'])
    print(f"  Loaded {len(df)} events from file")
else:
    print("\n⚠ No existing data found. Generating new dataset...")
    df = generate_synthetic_data(300)
    df.to_csv('synthetic_data.csv', index=False)
    print(f"  Generated {len(df)} events")

print("\n" + "="*70)
print(" CALCULATING RISK SCORES...")
print("="*70)

# Step 2: Calculate risk scores (same as app does)
engine = RiskEngine()
print("\n⏳ Computing embeddings and risk scores (this may take 10-15 seconds)...")
risk_df, similarity_clusters, temporal_clusters = engine.calculate_risk_scores(df)
print("✓ Risk calculation complete")

print("\n" + "="*70)
print(" ENRICHING DATASET WITH RISK DATA...")
print("="*70)

# Step 3: Merge original data with risk scores
merged_df = df.merge(
    risk_df[[
        'event_id', 'risk_score', 'risk_level',
        'severity_score', 'financial_score', 'vulnerability_score',
        'coordination_score', 'escalation_score', 'cluster_size', 'confidence'
    ]],
    on='event_id',
    how='left'
)

# Step 4: Add justifications
print("\n⏳ Generating justifications for each event...")
justifications = []
for idx, row in risk_df.iterrows():
    justification = engine.generate_justification(row)
    justifications.append({
        'event_id': row['event_id'],
        'justification': justification
    })

justification_df = pd.DataFrame(justifications)
final_df = merged_df.merge(justification_df, on='event_id', how='left')

# Step 5: Reorder columns for better readability
column_order = [
    'event_id',
    'timestamp',
    'risk_level',
    'risk_score',
    'confidence',
    'category',
    'city',
    'text_content',
    'estimated_financial_loss',
    'victim_type',
    'media_present',
    'sentiment_score',
    'cluster_id',
    'cluster_size',
    'severity_score',
    'financial_score',
    'vulnerability_score',
    'coordination_score',
    'escalation_score',
    'justification'
]

final_df = final_df[column_order]

# Step 6: Sort by risk score (highest first)
final_df = final_df.sort_values('risk_score', ascending=False).reset_index(drop=True)

print("\n" + "="*70)
print(" EXPORTING FILES...")
print("="*70)

# Step 7: Export multiple formats
exports = []

# 7.1: Complete dataset with all fields
filename1 = 'guardian_complete_data.csv'
final_df.to_csv(filename1, index=False)
exports.append(filename1)
print(f"\n✓ Exported: {filename1}")
print(f"  → Complete dataset with all fields ({len(final_df)} rows, {len(final_df.columns)} columns)")

# 7.2: High-risk events only
high_risk_df = final_df[final_df['risk_level'] == 'HIGH']
filename2 = 'guardian_high_risk_only.csv'
high_risk_df.to_csv(filename2, index=False)
exports.append(filename2)
print(f"\n✓ Exported: {filename2}")
print(f"  → High-risk events only ({len(high_risk_df)} rows)")

# 7.3: Summary statistics
summary_df = final_df.groupby('risk_level').agg({
    'event_id': 'count',
    'risk_score': ['mean', 'min', 'max'],
    'confidence': 'mean',
    'estimated_financial_loss': 'sum',
    'cluster_size': 'mean'
}).round(3)
filename3 = 'guardian_summary_statistics.csv'
summary_df.to_csv(filename3)
exports.append(filename3)
print(f"\n✓ Exported: {filename3}")
print(f"  → Summary statistics by risk level")

# 7.4: Coordination clusters
cluster_data = []
for idx, cluster in enumerate(similarity_clusters + temporal_clusters, 1):
    cluster_type = "Similarity" if 'avg_similarity' in cluster else "Temporal"
    cluster_data.append({
        'cluster_number': idx,
        'cluster_type': cluster_type,
        'cluster_size': cluster['cluster_size'],
        'anchor_event': cluster['anchor_id'],
        'member_events': ', '.join(cluster['member_ids'][:10]) + ('...' if len(cluster['member_ids']) > 10 else ''),
        'avg_similarity': cluster.get('avg_similarity', 'N/A'),
        'time_span_minutes': cluster.get('time_span_minutes', 'N/A')
    })

cluster_df = pd.DataFrame(cluster_data)
filename4 = 'guardian_coordination_clusters.csv'
cluster_df.to_csv(filename4, index=False)
exports.append(filename4)
print(f"\n✓ Exported: {filename4}")
print(f"  → Coordination cluster details ({len(cluster_df)} clusters)")

# 7.5: Top priority queue (top 50)
priority_df = final_df.head(50)[['event_id', 'risk_level', 'risk_score', 'category', 'city', 'cluster_size', 'justification']]
filename5 = 'guardian_priority_queue.csv'
priority_df.to_csv(filename5, index=False)
exports.append(filename5)
print(f"\n✓ Exported: {filename5}")
print(f"  → Top 50 priority events")

# 7.6: City-level risk aggregation
city_df = final_df.groupby('city').agg({
    'event_id': 'count',
    'risk_score': 'mean',
    'estimated_financial_loss': 'sum'
}).round(3)
city_df.columns = ['event_count', 'avg_risk_score', 'total_financial_loss']
city_df = city_df.sort_values('avg_risk_score', ascending=False)
filename6 = 'guardian_risk_by_city.csv'
city_df.to_csv(filename6)
exports.append(filename6)
print(f"\n✓ Exported: {filename6}")
print(f"  → Risk aggregated by city")

# 7.7: Category breakdown
category_df = final_df.groupby('category').agg({
    'event_id': 'count',
    'risk_score': ['mean', 'max'],
    'cluster_size': 'mean',
    'estimated_financial_loss': 'sum'
}).round(3)
filename7 = 'guardian_risk_by_category.csv'
category_df.to_csv(filename7)
exports.append(filename7)
print(f"\n✓ Exported: {filename7}")
print(f"  → Risk aggregated by category")

# Step 8: Print summary statistics
print("\n" + "="*70)
print(" DATA SUMMARY")
print("="*70)

print(f"\nTotal Events: {len(final_df)}")
print(f"\nRisk Distribution:")
risk_counts = final_df['risk_level'].value_counts()
for level in ['HIGH', 'MEDIUM', 'LOW']:
    count = risk_counts.get(level, 0)
    print(f"  {level:7s}: {count:3d} ({count/len(final_df)*100:5.1f}%)")

print(f"\nCategory Distribution:")
cat_counts = final_df['category'].value_counts()
for cat, count in cat_counts.items():
    print(f"  {cat:10s}: {count:3d} ({count/len(final_df)*100:5.1f}%)")

print(f"\nFinancial Statistics:")
print(f"  Total Exposure:  ₹{final_df['estimated_financial_loss'].sum():,.0f}")
print(f"  Average Loss:    ₹{final_df['estimated_financial_loss'].mean():,.0f}")
print(f"  Median Loss:     ₹{final_df['estimated_financial_loss'].median():,.0f}")

print(f"\nCoordination Detection:")
print(f"  Total Clusters:      {len(similarity_clusters) + len(temporal_clusters)}")
print(f"  Events in Clusters:  {len(final_df[final_df['cluster_size'] > 0])} ({len(final_df[final_df['cluster_size'] > 0])/len(final_df)*100:.1f}%)")
print(f"  Isolated Events:     {len(final_df[final_df['cluster_size'] == 0])}")

print(f"\nConfidence Metrics:")
print(f"  Average Confidence:  {final_df['confidence'].mean()*100:.1f}%")
print(f"  Median Confidence:   {final_df['confidence'].median()*100:.1f}%")

print("\n" + "="*70)
print(" SAMPLE DATA (Top 5 High-Risk Events)")
print("="*70)

sample = final_df.head(5)[['event_id', 'risk_level', 'risk_score', 'category', 'city', 'cluster_size']]
print("\n" + sample.to_string(index=False))

print("\n" + "="*70)
print(" EXPORT COMPLETE")
print("="*70)

print("\n📁 Files created:")
for filename in exports:
    file_size = os.path.getsize(filename) / 1024  # KB
    print(f"  ✓ {filename} ({file_size:.1f} KB)")

print("\n💡 Tips for analysis:")
print("  • Open guardian_complete_data.csv for full dataset")
print("  • Use guardian_high_risk_only.csv for priority cases")
print("  • Check guardian_coordination_clusters.csv for campaign details")
print("  • Review guardian_summary_statistics.csv for overview")

print("\n" + "="*70)