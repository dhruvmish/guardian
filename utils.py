import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def create_risk_heatmap(risk_df):
    """Create geographic risk heatmap"""
    city_risk = risk_df.groupby('city').agg({
        'risk_score': 'mean',
        'event_id': 'count'
    }).reset_index()
    city_risk.columns = ['city', 'avg_risk', 'event_count']

    # Assign approximate coordinates
    city_coords = {
        'Mumbai': (19.0760, 72.8777),
        'Delhi': (28.7041, 77.1025),
        'Bangalore': (12.9716, 77.5946),
        'Kolkata': (22.5726, 88.3639),
        'Chennai': (13.0827, 80.2707),
        'Hyderabad': (17.3850, 78.4867),
        'Pune': (18.5204, 73.8567),
        'Ahmedabad': (23.0225, 72.5714),
        'Jaipur': (26.9124, 75.7873),
        'Lucknow': (26.8467, 80.9462)
    }

    city_risk['lat'] = city_risk['city'].map(lambda x: city_coords.get(x, (0, 0))[0])
    city_risk['lon'] = city_risk['city'].map(lambda x: city_coords.get(x, (0, 0))[1])

    fig = px.scatter_geo(city_risk,
                         lat='lat',
                         lon='lon',
                         size='event_count',
                         color='avg_risk',
                         hover_name='city',
                         hover_data={'avg_risk': ':.2f', 'event_count': True, 'lat': False, 'lon': False},
                         color_continuous_scale='Reds',
                         size_max=50,
                         title='Risk Heatmap by City')

    fig.update_geos(scope='asia', center={'lat': 20, 'lon': 78}, projection_scale=3)
    fig.update_layout(height=500)

    return fig


def create_risk_breakdown_chart(event_risk):
    """Create bar chart showing risk component breakdown"""
    components = {
        'Severity': event_risk['severity_score'],
        'Financial': event_risk['financial_score'],
        'Vulnerability': event_risk['vulnerability_score'],
        'Coordination': event_risk['coordination_score'],
        'Escalation': event_risk['escalation_score']
    }

    fig = go.Figure(data=[
        go.Bar(x=list(components.keys()),
               y=list(components.values()),
               marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8'])
    ])

    fig.update_layout(
        title=f'Risk Components for {event_risk["event_id"]}',
        yaxis_title='Score',
        yaxis_range=[0, 1],
        height=300
    )

    return fig


def create_timeline_chart(df, risk_df):
    """Create timeline of events colored by risk"""
    merged = df.merge(risk_df[['event_id', 'risk_score', 'risk_level']], on='event_id')

    fig = px.scatter(merged,
                     x='timestamp',
                     y='city',
                     color='risk_level',
                     size='risk_score',
                     hover_data=['event_id', 'category'],
                     color_discrete_map={'HIGH': 'red', 'MEDIUM': 'orange', 'LOW': 'green'},
                     title='Event Timeline')

    fig.update_layout(height=400)

    return fig