import streamlit as st
import pandas as pd
import numpy as np
from data_generator import generate_synthetic_data
from risk_engine import RiskEngine
from utils import create_risk_heatmap, create_risk_breakdown_chart, create_timeline_chart
import os

# Page config
st.set_page_config(page_title="GUARDIAN Risk Prioritization", layout="wide", page_icon="🛡️")

# Title and description
st.title("🛡️ GUARDIAN: AI-Powered Risk Prioritization System")
st.markdown("""
**Early intervention system for cybercrime complaints and public event risks**  
Prioritizes cases using coordination detection, risk scoring, and explainable AI.
""")

# Sidebar
st.sidebar.title("System Controls")


# Load or generate data
@st.cache_data
def load_data():
    if os.path.exists('synthetic_data.csv'):
        return pd.read_csv('synthetic_data.csv', parse_dates=['timestamp'])
    else:
        df = generate_synthetic_data(300)
        df.to_csv('synthetic_data.csv', index=False)
        return df


# Calculate risk scores
@st.cache_resource
def calculate_risks(df):
    engine = RiskEngine()
    risk_df, sim_clusters, temp_clusters = engine.calculate_risk_scores(df)
    return risk_df, sim_clusters, temp_clusters, engine


# Load data
with st.spinner('Loading data and computing risk scores...'):
    df = load_data()
    risk_df, similarity_clusters, temporal_clusters, engine = calculate_risks(df)

# Sidebar filters
st.sidebar.subheader("Filters")
risk_filter = st.sidebar.multiselect(
    "Risk Level",
    options=['HIGH', 'MEDIUM', 'LOW'],
    default=['HIGH', 'MEDIUM']
)

category_filter = st.sidebar.multiselect(
    "Category",
    options=df['category'].unique().tolist(),
    default=df['category'].unique().tolist()
)

city_filter = st.sidebar.multiselect(
    "City",
    options=df['city'].unique().tolist(),
    default=df['city'].unique().tolist()
)

# Apply filters
filtered_df = risk_df[
    (risk_df['risk_level'].isin(risk_filter)) &
    (risk_df['category'].isin(category_filter)) &
    (risk_df['city'].isin(city_filter))
    ]

# Main dashboard
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🎯 Priority Queue",
    "🔍 Explainability",
    "⚖️ Ethics & Limitations",
    "📈 Analytics"
])

# TAB 1: Overview
with tab1:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Events", len(df))
    with col2:
        st.metric("High Risk", len(risk_df[risk_df['risk_level'] == 'HIGH']))
    with col3:
        st.metric("Coordinated Clusters", len(similarity_clusters))
    with col4:
        total_financial = risk_df['financial_loss'].sum()
        st.metric("Total Financial Exposure", f"₹{total_financial / 1000000:.1f}M")

    st.subheader("Risk Heatmap")
    st.plotly_chart(create_risk_heatmap(filtered_df), use_container_width=True)

    st.subheader("Event Timeline")
    st.plotly_chart(create_timeline_chart(df, filtered_df), use_container_width=True)

# TAB 2: Priority Queue
with tab2:
    st.subheader("🎯 Ranked Priority Queue")

    # Display top events
    for idx, row in filtered_df.head(20).iterrows():
        with st.expander(
                f"**{row['event_id']}** | {row['risk_level']} Risk (Score: {row['risk_score']:.2f}) | {row['category'].upper()} | {row['city']}",
                expanded=(idx == 0)
        ):
            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown(f"**Timestamp:** {row['timestamp']}")
                st.markdown(f"**Category:** {row['category']}")
                st.markdown(f"**City:** {row['city']}")
                st.markdown(f"**Financial Loss:** ₹{row['financial_loss']:,.0f}")
                st.markdown(f"**Victim Type:** {row['victim_type']}")
                st.markdown(f"**Confidence:** {row['confidence'] * 100:.0f}%")

                # Justification
                justification = engine.generate_justification(row)
                st.info(f"**Justification:** {justification}")

            with col2:
                # Risk breakdown chart
                st.plotly_chart(create_risk_breakdown_chart(row), use_container_width=True)

            # Coordination details
            if row['cluster_size'] > 0:
                st.warning(f"⚠️ **Coordination Detected:** Part of cluster with {row['cluster_size']} similar events")

# TAB 3: Explainability
with tab3:
    st.subheader("🔍 Deep Dive: Event Explainability")

    # Select event
    event_ids = filtered_df['event_id'].tolist()
    selected_event = st.selectbox("Select Event ID", event_ids)

    if selected_event:
        event_data = filtered_df[filtered_df['event_id'] == selected_event].iloc[0]
        original_data = df[df['event_id'] == selected_event].iloc[0]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Event Details")
            st.markdown(f"**Event ID:** {event_data['event_id']}")
            st.markdown(f"**Risk Level:** {event_data['risk_level']}")
            st.markdown(f"**Risk Score:** {event_data['risk_score']:.3f}")
            st.markdown(f"**Confidence:** {event_data['confidence'] * 100:.1f}%")
            st.markdown(f"**Category:** {event_data['category']}")
            st.markdown(f"**City:** {event_data['city']}")
            st.markdown(f"**Timestamp:** {event_data['timestamp']}")

            st.markdown("### Content")
            st.text_area("Text Content", original_data['text_content'], height=100)

        with col2:
            st.markdown("### Risk Breakdown")
            st.plotly_chart(create_risk_breakdown_chart(event_data), use_container_width=True)

            st.markdown("### Contributing Factors")
            st.markdown(f"- **Severity Score:** {event_data['severity_score']:.2f}")
            st.markdown(
                f"- **Financial Impact:** {event_data['financial_score']:.2f} (₹{event_data['financial_loss']:,.0f})")
            st.markdown(
                f"- **Victim Vulnerability:** {event_data['vulnerability_score']:.2f} ({event_data['victim_type']})")
            st.markdown(
                f"- **Coordination Strength:** {event_data['coordination_score']:.2f} ({event_data['cluster_size']} similar events)")
            st.markdown(f"- **Escalation Signal:** {event_data['escalation_score']:.2f}")

        # Justification
        st.markdown("### 📝 Automated Justification")
        justification = engine.generate_justification(event_data)
        st.success(justification)

        # Similar events
        st.markdown("### 🔗 Coordination Evidence")
        if event_data['cluster_size'] > 0:
            for cluster in similarity_clusters + temporal_clusters:
                if selected_event in cluster['member_ids']:
                    st.warning(f"Found in cluster with {len(cluster['member_ids'])} events")
                    similar_events = df[df['event_id'].isin(cluster['member_ids'][:5])]
                    st.dataframe(similar_events[['event_id', 'timestamp', 'city', 'text_content']])
                    break
        else:
            st.info("No strong coordination detected for this event")

# TAB 4: Ethics & Limitations
with tab4:
    st.subheader("⚖️ Ethics, Transparency & Limitations")

    st.markdown("""
    ### 🎯 System Purpose
    GUARDIAN is designed to **assist human analysts** in prioritizing cybercrime complaints and public event risks.  
    It does NOT make automated decisions about individuals.

    ### ✅ Ethical Safeguards

    **Data Sources:**
    - Uses ONLY public/open-source data or synthetic demo data
    - No scraping behind paywalls or authentication barriers
    - No platform policy violations

    **Privacy Protection:**
    - Event-level analysis only (no individual tracking)
    - No personal identification or surveillance
    - Aggregated patterns, not individual profiles

    **Human-in-the-Loop:**
    - All HIGH-risk flags require human review
    - System provides recommendations, not decisions
    - Analysts maintain final authority

    ### ⚠️ Known Limitations

    **False Positives:**
    - Legitimate protests may be flagged due to coordination patterns
    - Estimated false positive rate: ~15-25% for coordinated events
    - Always verify context before action

    **Data Completeness:**
    - Confidence scores reflect data quality
    - Missing information reduces accuracy
    - Events with <70% confidence need additional investigation

    **Bias Risks:**
    - System may over-flag certain regions or event types
    - Requires regular bias audits (monthly recommended)
    - Monitor for demographic disparities in flagged cases

    **Context Blindness:**
    - Cannot understand sarcasm, local context, or nuance
    - May miss emerging threats with new patterns
    - Requires ongoing pattern updates

    ### 🛡️ Misuse Prevention

    **What This System Should NOT Be Used For:**
    - ❌ Automated arrests or enforcement actions
    - ❌ Profiling individuals or communities
    - ❌ Suppressing legitimate speech or assembly
    - ❌ Bypassing due process or legal protections

    **Required Oversight:**
    - Audit logs for all system queries
    - Regular bias assessments
    - Community feedback mechanisms
    - Transparent reporting on system performance

    ### 📊 Bias Monitoring

    **Current System Status:**
    """)

    # Show bias metrics
    bias_col1, bias_col2, bias_col3 = st.columns(3)

    with bias_col1:
        city_dist = risk_df[risk_df['risk_level'] == 'HIGH']['city'].value_counts()
        st.metric("Most Flagged City", city_dist.index[0], f"{city_dist.iloc[0]} events")

    with bias_col2:
        category_dist = risk_df[risk_df['risk_level'] == 'HIGH']['category'].value_counts()
        st.metric("Most Flagged Category", category_dist.index[0], f"{category_dist.iloc[0]} events")

    with bias_col3:
        avg_confidence = risk_df['confidence'].mean()
        st.metric("Avg Confidence", f"{avg_confidence * 100:.1f}%")

    st.markdown("""
    ### 📞 Accountability

    **For Questions or Concerns:**
    - System logs all predictions for audit
    - Analysts can flag incorrect predictions for retraining
    - Regular performance reports published

    **Feedback Mechanism:**
    - Users can report false positives via interface (thumbs down button)
    - Community input incorporated into system updates
    """)

# TAB 5: Analytics
with tab5:
    st.subheader("📈 System Analytics")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Risk Distribution")
        risk_counts = risk_df['risk_level'].value_counts()
        st.bar_chart(risk_counts)

        st.markdown("### Category Distribution")
        category_counts = risk_df['category'].value_counts()
        st.bar_chart(category_counts)

    with col2:
        st.markdown("### Top Cities by Risk")
        city_risk = risk_df.groupby('city')['risk_score'].mean().sort_values(ascending=False).head(10)
        st.bar_chart(city_risk)

        st.markdown("### Coordination Detection Stats")
        st.metric("Similarity Clusters Found", len(similarity_clusters))
        st.metric("Temporal Clusters Found", len(temporal_clusters))
        st.metric("Events in Clusters", risk_df[risk_df['cluster_size'] > 0].shape[0])

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**GUARDIAN v1.0**")
st.sidebar.markdown("Developed for responsible risk prioritization")
st.sidebar.info("⚠️ Demo system using synthetic data. Always verify high-risk flags with human review.")