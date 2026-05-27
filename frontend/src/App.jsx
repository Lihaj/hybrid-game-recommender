import React, { useState } from 'react';
import './index.css';

function App() {
  const [userId, setUserId] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [recommendations, setRecommendations] = useState([]);

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!userId.trim()) return;

    setLoading(true);
    setError(null);

    try {
      // In production this URL would be relative or environment variable based
      const response = await fetch(`http://localhost:8000/api/recommend/${userId}`);
      if (!response.ok) {
        if (response.status === 503) {
           throw new Error('Recommender model is still loading, please try again in a few moments.');
        }
        throw new Error('Failed to fetch recommendations. Please check the user ID and try again.');
      }
      const data = await response.json();
      setRecommendations(data.recommendations || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header>
        <h1 className="title">NextPlay</h1>
        <p className="subtitle">Discover your next favorite game with our hybrid AI recommender.</p>
      </header>

      <form className="search-section" onSubmit={handleSearch}>
        <input
          type="text"
          className="search-input"
          placeholder="Enter your User ID (e.g. user_4971)"
          value={userId}
          onChange={(e) => setUserId(e.target.value)}
        />
        <button type="submit" className="search-button" disabled={loading || !userId.trim()}>
          {loading ? 'Searching...' : 'Find Games'}
        </button>
      </form>

      {error && <div className="error">{error}</div>}

      {loading && <div className="loading">Analyzing your gaming profile...</div>}

      {!loading && !error && recommendations.length > 0 && (
        <div className="results-grid">
          {recommendations.map((game) => (
            <div key={game.game_id} className="game-card">
              <div className="game-image-container">
                {game.cover_image ? (
                  <img src={game.cover_image} alt={game.name} className="game-image" loading="lazy" />
                ) : (
                  <div className="no-image">No Cover Available</div>
                )}
              </div>
              <div className="game-info">
                <h3 className="game-title">{game.name}</h3>
                <div className="game-genres">{game.genres}</div>
                <div className="game-scores">
                  <span className="score-badge">CB: {game.cb_score.toFixed(2)}</span>
                  <span className="score-badge">CF: {game.cf_score.toFixed(2)}</span>
                  <span className="score-badge hybrid">Match: {(game.hybrid_score * 100).toFixed(0)}%</span>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {!loading && !error && recommendations.length === 0 && userId && (
         <div style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
           Enter a user ID above to get recommendations. Try "user_4971" or "testuser".
         </div>
      )}
    </div>
  );
}

export default App;
