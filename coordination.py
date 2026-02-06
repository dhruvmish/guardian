import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import timedelta
import networkx as nx


class CoordinationDetector:
    def __init__(self):
        # Use lightweight model for speed
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = None

    def compute_embeddings(self, texts):
        """Compute embeddings for text content"""
        self.embeddings = self.model.encode(texts, show_progress_bar=False)
        return self.embeddings

    def detect_similarity_clusters(self, df, threshold=0.75):
        """Detect groups of similar posts"""
        if self.embeddings is None:
            self.compute_embeddings(df['text_content'].tolist())

        # Compute pairwise similarity
        similarity_matrix = cosine_similarity(self.embeddings)

        # Find coordinated clusters
        clusters = []
        processed = set()

        for i in range(len(df)):
            if i in processed:
                continue

            similar_indices = np.where(similarity_matrix[i] > threshold)[0]
            if len(similar_indices) >= 3:  # At least 3 similar posts
                cluster = {
                    'anchor_id': df.iloc[i]['event_id'],
                    'cluster_size': len(similar_indices),  # KEY FIX: Always use 'cluster_size'
                    'member_ids': df.iloc[similar_indices]['event_id'].tolist(),
                    'avg_similarity': similarity_matrix[i][similar_indices].mean(),
                    'type': 'similarity'  # Added type identifier
                }
                clusters.append(cluster)
                processed.update(similar_indices)

        return clusters

    def detect_temporal_clusters(self, df, time_window_minutes=15):
        """Detect posts clustered in time"""
        df_sorted = df.sort_values('timestamp').reset_index(drop=True)
        temporal_clusters = []
        processed = set()

        for i in range(len(df_sorted)):
            if i in processed:
                continue

            current_time = df_sorted.iloc[i]['timestamp']
            window_end = current_time + timedelta(minutes=time_window_minutes)

            # Find posts in time window
            mask = (df_sorted['timestamp'] >= current_time) & (df_sorted['timestamp'] <= window_end)
            window_posts = df_sorted[mask]

            if len(window_posts) >= 5:  # At least 5 posts in window
                cluster = {
                    'anchor_id': df_sorted.iloc[i]['event_id'],
                    'cluster_size': len(window_posts),  # KEY FIX: Changed from 'window_size' to 'cluster_size'
                    'time_span_minutes': (window_posts['timestamp'].max() - window_posts[
                        'timestamp'].min()).total_seconds() / 60,
                    'member_ids': window_posts['event_id'].tolist(),
                    'type': 'temporal'  # Added type identifier
                }
                temporal_clusters.append(cluster)
                processed.update(window_posts.index)

        return temporal_clusters

    def build_coordination_graph(self, df, similarity_threshold=0.75):
        """Build network graph of coordinated events"""
        if self.embeddings is None:
            self.compute_embeddings(df['text_content'].tolist())

        similarity_matrix = cosine_similarity(self.embeddings)

        G = nx.Graph()
        for i in range(len(df)):
            G.add_node(df.iloc[i]['event_id'])

        # Add edges for similar posts
        for i in range(len(df)):
            for j in range(i + 1, len(df)):
                if similarity_matrix[i][j] > similarity_threshold:
                    G.add_edge(df.iloc[i]['event_id'], df.iloc[j]['event_id'],
                               weight=similarity_matrix[i][j])

        return G

    def get_coordination_score(self, event_id, df, clusters):
        """Calculate coordination score for an event"""
        # Check if event is in any cluster
        max_cluster_size = 0
        max_similarity = 0

        for cluster in clusters:
            if event_id in cluster['member_ids']:
                # KEY FIX: Now all clusters have 'cluster_size'
                max_cluster_size = max(max_cluster_size, cluster['cluster_size'])

                # Only similarity clusters have avg_similarity
                if 'avg_similarity' in cluster:
                    max_similarity = max(max_similarity, cluster['avg_similarity'])

        # Normalize: larger clusters = higher coordination
        coordination_score = min(max_cluster_size / 20.0, 1.0) * 0.7 + max_similarity * 0.3

        return coordination_score, max_cluster_size