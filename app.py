"""
app.py — Flask Web Application
================================
Serves the game recommendation system via REST API and web UI.

Endpoints:
    GET  /                          Web UI
    GET  /api/search?q=&limit=      Search games by name (punctuation-normalised)
    POST /api/recommend             Recommendations by game_id
    GET  /api/game/<id>             Game details
    GET  /api/similar/<id>?k=       Similar games
    GET  /api/genre?genre=&k=       Genre search
    POST /api/vibe                  Semantic vibe search
    GET  /api/explain               Explain similarity between two games
    GET  /api/health                Health check

Run:        python app.py
Production: gunicorn -w 4 -b 0.0.0.0:5000 app:app
"""

import logging
import os

from dotenv import load_dotenv
load_dotenv()

import time
import math  # Moved to top
from datetime import datetime

from flask import Flask, jsonify, render_template, request

import data_loader
from recommender import GameRecommender

from llm_utils import generate_explanation

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# ── App ────────────────────────────────────────────────────────────────────────
# templates/ directory must contain index.html; static/ holds CSS/JS assets.
app = Flask(__name__, template_folder="templates", static_folder="static")

GAMES_FILE      = os.environ.get("GAMES_FILE",      "games_enriched_raw.csv")
EMBEDDINGS_FILE = os.environ.get("EMBEDDINGS_FILE", "embeddings.npy")

logger.info("Loading recommendation engine...")
try:
    recommender = GameRecommender(
        embeddings_path=EMBEDDINGS_FILE,
        metadata_path=GAMES_FILE,
    )
    logger.info(f"Engine ready: {recommender.loaded_games} games, dim={recommender.embedding_dim}")
except FileNotFoundError as e:
    logger.error(f"Data files not found: {e}. Run the pipeline first.")
    recommender = None


# ── Helpers ────────────────────────────────────────────────────────────────────

def _check_engine():
    if recommender is None:
        return jsonify({
            "status": "error",
            "message": "Recommendation engine not loaded. Run the pipeline first.",
        }), 503
    return None


def _timed_response(data: dict, status: int = 200):
    data["timestamp"] = datetime.utcnow().isoformat() + "Z"
    return jsonify(data), status


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/search", methods=["GET"])
def api_search():
    """
    Search games by name. Handles punctuation differences automatically
    (e.g. "counter strike" matches "Counter-Strike").

    Query params:
        q     (str, required)
        limit (int, optional) [default: 15, max: 50]
    """
    err = _check_engine()
    if err:
        return err

    query = request.args.get("q", "").strip()
    if not query:
        return _timed_response({"status": "error", "message": "Search query required"}, 400)

    limit = min(int(request.args.get("limit", 15)), 50)
    t0 = time.perf_counter()

    results = data_loader.search_games(recommender.df, query, top_n=limit)
    results_list = results.fillna("").to_dict(orient="records")

    return _timed_response({
        "status": "success",
        "query": query,
        "results": results_list,
        "total_results": len(results_list),
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    """
    Get recommendations for a game.

    Body (JSON):
        game_id (int, required)
        k       (int, optional) [default: 10]
        filters (dict, optional)
    """
    err = _check_engine()
    if err:
        return err

    body = request.get_json(silent=True) or {}
    game_id = body.get("game_id")
    if game_id is None:
        return _timed_response({"status": "error", "message": "game_id is required"}, 400)

    k = min(int(body.get("k", 10)), 50)
    filters = body.get("filters")

    game = data_loader.get_game_by_id(recommender.df, int(game_id))
    if game is None:
        return _timed_response({"status": "error", "message": f"Game {game_id} not found"}, 404)

    t0 = time.perf_counter()
    recs = recommender.get_recommendations(int(game_id), k=k, filters=filters)

    return _timed_response({
        "status": "success",
        "game_id": game_id,
        "game_name": game["title"],
        "recommendations": recs,
        "total": len(recs),
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })


@app.route("/api/game/<int:game_id>", methods=["GET"])
def api_get_game(game_id: int):
    """Get details for a specific game."""
    err = _check_engine()
    if err:
        return err

    game = data_loader.get_game_by_id(recommender.df, game_id)
    if game is None:
        return _timed_response({"status": "error", "message": f"Game {game_id} not found"}, 404)

    game = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in game.items()}
    return _timed_response({"status": "success", "game": game})


@app.route("/api/similar/<int:game_id>", methods=["GET"])
def api_similar_games(game_id: int):
    """
    Find similar games by game_id.

    Query params:
        k              (int, optional)   [default: 10]
        min_similarity (float, optional) [default: 0.3]
    """
    err = _check_engine()
    if err:
        return err

    k = min(int(request.args.get("k", 10)), 50)
    min_sim = float(request.args.get("min_similarity", 0.3))

    game = data_loader.get_game_by_id(recommender.df, game_id)
    if game is None:
        return _timed_response({"status": "error", "message": f"Game {game_id} not found"}, 404)

    t0 = time.perf_counter()
    recs = recommender.get_recommendations(game_id, k=k, min_score=min_sim)

    return _timed_response({
        "status": "success",
        "reference_game": game["title"],
        "similar_count": len(recs),
        "similar_games": recs,
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })


@app.route("/api/genre", methods=["GET"])
def api_genre_search():
    """
    Search games by genre tag(s), sorted by quality score.
    Supports comma-separated genres for multi-genre search.
    """
    err = _check_engine()
    if err:
        return err

    genre_raw = request.args.get("genre", "").strip()
    clean_genres = [g.strip().lower() for g in genre_raw.split(",") if g.strip()]
    genre = ",".join(clean_genres)

    if not genre:
        return _timed_response({"status": "error", "message": "genre param required"}, 400)

    k = min(int(request.args.get("k", 20)), 100)
    
    # 1. Capture the max_price filter from the URL
    filters = None
    max_price = request.args.get("max_price")
    if max_price is not None:
        try:
            filters = {"max_price": float(max_price)}
        except ValueError:
            pass # Ignore invalid price inputs

    t0 = time.perf_counter()
    
    # 2. Pass the filters to your recommender engine
    # (Note: Ensure your GameRecommender.genre_search method accepts the 'filters' kwarg!)
    results = recommender.genre_search(genre, k=k, filters=filters)

    return _timed_response({
        "status": "success",
        "genre": genre,
        "results": results,
        "total": len(results),
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

@app.route("/api/vibe", methods=["POST"])
def api_vibe_search():
    """
    Semantic vibe search: describe a game in plain language.

    Body (JSON):
        query   (str, required)
        k       (int, optional)    [default: 10]
        filters (dict, optional)
    """
    err = _check_engine()
    if err:
        return err

    body = request.get_json(silent=True) or {}
    query = body.get("query", "").strip()
    if not query:
        return _timed_response({"status": "error", "message": "query is required"}, 400)

    k = min(int(body.get("k", 10)), 50)
    filters = body.get("filters")

    t0 = time.perf_counter()
    try:
        results = recommender.vibe_search(query, k=k, filters=filters)
    except Exception as e:
        logger.error(f"Vibe search failed: {e}")
        return _timed_response({"status": "error", "message": "Search service temporarily unavailable"}, 503)

    extracted_features = results[0].get("extracted_features", []) if results else []
    clean_query  = results[0].get("clean_query", query) if results else query
    filter_mode  = results[0].get("filter_mode", "none") if results else "none"

    return _timed_response({
        "status": "success",
        "query": query,
        "clean_query": clean_query,
        "extracted_features": extracted_features,
        "filter_mode": filter_mode,
        "results": results,
        "total": len(results),
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })


@app.route("/api/explain", methods=["GET"])
def api_explain():
    err = _check_engine()
    if err:
        return err

    try:
        game_id = int(request.args["game_id"])
        similar_game_id = int(request.args["similar_game_id"])
    except (KeyError, ValueError):
        return _timed_response({"status": "error", "message": "game_id and similar_game_id required"}, 400)

    explanation = recommender.explain_recommendation(game_id, similar_game_id)
    if "error" in explanation:
        return _timed_response({"status": "error", "message": explanation["error"]}, 404)

    return _timed_response({"status": "success", **explanation})

@app.route("/api/explain_vibe", methods=["POST"])
def api_explain_vibe():
    err = _check_engine()
    if err:
        return err

    body = request.get_json(silent=True) or {}
    query = body.get("query", "").strip()

    raw_game_id = body.get("game_id")
    if raw_game_id is None:
        return _timed_response({"status": "error", "message": "game_id is required"}, 400)
    try:
        game_id = int(raw_game_id)
    except (TypeError, ValueError):
        return _timed_response({"status": "error", "message": "game_id must be an integer"}, 400)

    game = data_loader.get_game_by_id(recommender.df, game_id)
    if not game:
        return jsonify({"status": "error", "message": "Game not found"}), 404

    # 🔥 Use query as "context"
    explanation = generate_explanation(
        {"title": query, "tags": query, "description": query},
        game,
        shared_tags=[],
        similarity_score=0.0
    )

    return jsonify({
        "status": "success",
        "explanation": explanation
    })

@app.route("/api/health", methods=["GET"])
def api_health():
    if recommender is None:
        return jsonify({"status": "unhealthy", "reason": "Engine not loaded"}), 503
    return jsonify({
        "status":        "healthy",
        "loaded_games":  recommender.loaded_games,
        "embedding_dim": recommender.embedding_dim,
        "timestamp":     datetime.utcnow().isoformat() + "Z",
    })


# ── Error Handlers ─────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "message": "Resource not found"}), 404

@app.errorhandler(500)
def server_error(e):
    logger.error(f"Server error: {e}")
    return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.errorhandler(400)
def bad_request(e):
    return jsonify({"status": "error", "message": "Bad request"}), 400


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Game Recommender")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logger.info(f"Starting server at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)