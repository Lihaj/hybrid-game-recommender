import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, KNNBasic
from surprise.model_selection import train_test_split as surprise_train_test_split
import os

class HybridRecommender:
    def __init__(self, ratings_path='../game_ratings.csv', games_path='../games_metadata_5k.csv'):
        print("Initializing Hybrid Recommender System...")
        
        # Load Data
        self.ratings_df = pd.read_csv(ratings_path)
        self.games_df = pd.read_csv(games_path)
        
        # Data Cleaning
        self.ratings_df.dropna(subset=['user_id', 'game_id', 'rating'], inplace=True)
        self.games_df.dropna(subset=['game_id', 'name'], inplace=True)
        self.games_df['description'] = self.games_df['description'].fillna('')
        self.games_df['genres'] = self.games_df['genres'].fillna('')
        
        # Preprocessing for Content Based
        print("Building Content-Based Features...")
        self.games_df['description'] = self.games_df['description'].apply(lambda x: re.sub('<[^<]+>', '', str(x)))
        self.games_df['genres'] = self.games_df['genres'].str.replace(',', ' ')
        self.games_df['content_features'] = self.games_df['genres'] + " " + self.games_df['description']
        
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.games_df['content_features'])
        self.indices = pd.Series(self.games_df.index, index=self.games_df['game_id']).drop_duplicates()
        
        # Preprocessing for Collaborative Filtering
        print("Training Collaborative Filtering Model...")
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(self.ratings_df[['user_id', 'game_id', 'rating']], reader)
        trainset, _ = surprise_train_test_split(data, test_size=0.2, random_state=42)
        
        sim_options = {
            'name': 'pearson',
            'user_based': False
        }
        self.knn_model = KNNBasic(sim_options=sim_options, random_state=42)
        self.knn_model.fit(trainset)
        
        print("Hybrid Recommender System Ready!")

    def get_content_based_recommendations(self, user_id, n_recommendations=30):
        user_liked = self.ratings_df[(self.ratings_df['user_id'] == user_id) & (self.ratings_df['rating'] >= 4)]
        user_rated = set(self.ratings_df[self.ratings_df['user_id'] == user_id]['game_id'])

        if len(user_liked) == 0:
            all_games = set(self.games_df['game_id'])
            unplayed = list(all_games - user_rated)
            return unplayed[:n_recommendations]

        liked_game_ids = user_liked['game_id'].tolist()
        valid_liked_ids = [gid for gid in liked_game_ids if gid in self.indices]
        liked_indices = [self.indices[gid] for gid in valid_liked_ids]

        if not liked_indices:
             all_games = set(self.games_df['game_id'])
             unplayed = list(all_games - user_rated)
             return unplayed[:n_recommendations]

        liked_vectors = self.tfidf_matrix[liked_indices]
        user_profile_vector = np.asarray(liked_vectors.mean(axis=0))

        similarities = cosine_similarity(user_profile_vector, self.tfidf_matrix)[0]

        recommendations = []
        for idx, sim_score in enumerate(similarities):
            game_id = self.games_df.iloc[idx]['game_id']
            if game_id not in user_rated:
                recommendations.append((game_id, sim_score))

        recommendations.sort(key=lambda x: x[1], reverse=True)
        return [game_id for game_id, score in recommendations[:n_recommendations]]

    def get_item_cf_recommendations(self, user_id, n_recommendations=30):
        all_game_ids = self.ratings_df['game_id'].unique()
        user_rated = set(self.ratings_df[self.ratings_df['user_id'] == user_id]['game_id'])
        unplayed_games = [game_id for game_id in all_game_ids if game_id not in user_rated]

        predictions = [self.knn_model.predict(user_id, game_id) for game_id in unplayed_games]
        predictions.sort(key=lambda x: x.est, reverse=True)

        top_game_ids = [pred.iid for pred in predictions[:n_recommendations]]
        return top_game_ids

    def get_dynamic_hybrid_recommendations(self, user_id, n_recommendations=5, threshold=5):
        user_rating_count = len(self.ratings_df[self.ratings_df['user_id'] == user_id])

        if user_rating_count < threshold:
            weight_content = 0.80
            weight_cf = 0.20
        else:
            weight_content = 0.50
            weight_cf = 0.50

        cb_recs = self.get_content_based_recommendations(user_id, n_recommendations=30)
        cf_recs = self.get_item_cf_recommendations(user_id, n_recommendations=30)

        cb_scores = {}
        cf_scores = {}
        hybrid_scores = {}

        for rank, game_id in enumerate(cb_recs, 1):
            score = (31 - rank) / 30
            cb_scores[game_id] = score
            hybrid_scores[game_id] = hybrid_scores.get(game_id, 0) + (weight_content * score)

        for rank, game_id in enumerate(cf_recs, 1):
            score = (31 - rank) / 30
            cf_scores[game_id] = score
            hybrid_scores[game_id] = hybrid_scores.get(game_id, 0) + (weight_cf * score)

        sorted_recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        top_hybrid_game_ids = [game_id for game_id, score in sorted_recs[:n_recommendations]]

        recommended_games = self.games_df[self.games_df['game_id'].isin(top_hybrid_game_ids)].copy()
        
        recommended_games['cb_score'] = recommended_games['game_id'].map(lambda x: cb_scores.get(x, 0)).round(3)
        recommended_games['cf_score'] = recommended_games['game_id'].map(lambda x: cf_scores.get(x, 0)).round(3)
        recommended_games['hybrid_score'] = recommended_games['game_id'].map(lambda x: hybrid_scores.get(x, 0)).round(3)

        recommended_games['cover_image'] = recommended_games['cover_image'].fillna('')

        final_recs = recommended_games[['game_id', 'name', 'genres', 'cover_image', 'cb_score', 'cf_score', 'hybrid_score']].sort_values(by='hybrid_score', ascending=False)
        
        return final_recs.to_dict(orient='records')
