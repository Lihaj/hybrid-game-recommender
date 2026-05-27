from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from recommender import HybridRecommender

app = FastAPI(title="Game Recommendation API")

# Add CORS middleware to allow the React frontend to communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with the frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the recommender (this takes some time on startup)
recommender = None

@app.on_event("startup")
async def startup_event():
    global recommender
    # We load it synchronously here on startup, which will block until done
    recommender = HybridRecommender(
        ratings_path='../game_ratings.csv',
        games_path='../games_metadata_5k.csv'
    )

@app.get("/")
def read_root():
    return {"message": "Welcome to the Game Recommendation API"}

@app.get("/api/recommend/{user_id}")
def get_recommendations(user_id: str, n: int = 10):
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender model is still loading, please try again later.")
    
    try:
        recommendations = recommender.get_dynamic_hybrid_recommendations(user_id=user_id, n_recommendations=n)
        return {"user_id": user_id, "recommendations": recommendations}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
