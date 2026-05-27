from recommender import HybridRecommender

def main():
    print("Testing recommender initialization...")
    try:
        recommender = HybridRecommender(
            ratings_path='../game_ratings.csv',
            games_path='../games_metadata_5k.csv'
        )
        print("Initialization successful.")
        recs = recommender.get_dynamic_hybrid_recommendations('user_4971', n_recommendations=2)
        print(f"Test user_4971: {recs}")
    except Exception as e:
        print(f"Error during initialization or prediction: {e}")

if __name__ == '__main__':
    main()
