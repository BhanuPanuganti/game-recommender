# 🎮 Game Recommender System (Semantic + Vibe Search)

A full-stack **semantic game recommendation system** that allows users to discover games using:

* 🔍 Game-based similarity
* 🎯 Genre filtering
* 💬 Natural language "vibe" search (e.g., *"peaceful exploration game"*)

Deployed with a live demo and built using modern NLP + embedding techniques.

---

## 🚀 Live Demo

👉 https://huggingface.co/spaces/Bvcxz123/game-recommender

---

## 🧠 Key Features

* 🔎 **Semantic Search**

  * Uses sentence embeddings to find similar games beyond keyword matching

* 🎮 **Game-to-Game Recommendation**

  * Finds top-N similar games using vector similarity

* 💬 **Vibe Search (Natural Language)**

  * Convert user intent into meaningful recommendations

* 🧾 **Explainability ("Why this game?")**

  * Generates short explanations using LLM + fallback logic

* ⚡ **Fast Retrieval**

  * Precomputed embeddings for efficient real-time recommendations

---

## 🏗️ Tech Stack

* **Backend:** Flask
* **ML/NLP:** SentenceTransformers (`multi-qa-mpnet-base-dot-v1`, 768-dim)
* **Similarity:** Raw dot product (brute force with numpy; scores are not 0-1)
* **LLM:** Groq API (for "why this game?" explanations; model set by `GROQ_MODEL`, default `openai/gpt-oss-20b`)
* **Query parsing:** Keyword feature extractor (co-op, PvP, VR, ...) — no LLM
* **Frontend:** HTML + JS (custom UI)
* **Deployment:** Hugging Face Spaces (Docker)

---

## 📊 Dataset

* ~44,000+ games
* Includes:

  * Title, tags, descriptions
  * Ratings, price, features

---

## 🧬 How It Works

1. Game metadata is processed into text features
2. Sentence embeddings are generated using transformer models
3. Similarity is computed using vector search
4. User queries (vibe search) are embedded and matched against games
5. Optional LLM layer generates explanations

---

## 📁 Project Structure

```
app.py                  # Flask app (API + routes)
recommender.py         # Core recommendation logic
data_loader.py         # Data loading utilities
feature_extractor.py   # Feature engineering
llm_utils.py           # LLM integration (Groq)

templates/
  └── index.html       # Frontend UI

embeddings.npy         # Precomputed embeddings
games_enriched_raw.csv # Dataset

requirements.txt
Dockerfile
```

---

## ⚙️ Setup (Local)

```bash
git clone https://github.com/your-username/game-recommender.git
cd game-recommender

pip install -r requirements.txt

# Build the data (needs games.csv + games_metadata.json, optional steam_tags.json)
python 01_data_prep.py
python 01_fetch_tags.py
python 02_build_and_embed.py
python 03_evaluate.py          # optional: writes evaluation_report.json

python app.py                  # http://localhost:7860  (override with PORT or --port)
```

---

## 🔑 Environment Variables

Create a `.env` file or set in environment:

```
GROQ_API_KEY=your_groq_key          # https://console.groq.com/keys
GROQ_MODEL=openai/gpt-oss-20b       # optional
```

On Hugging Face Spaces, add `GROQ_API_KEY` under **Settings → Variables and secrets**
(the older misspelling `GROK_API_KEY` is also accepted). `GET /api/health` shows
whether the key is set and the last LLM error, and each "Why this?" response includes
`explanation_source` (`llm` or `fallback`) plus `llm_error` when it fell back.

```
```

---

## 📏 Evaluation

`03_evaluate.py` measures item-to-item recommendations exactly as the app ranks them
(raw dot product, query game excluded) and reports **every metric next to a random
baseline** — a metric is only meaningful relative to its baseline.

* **Tag relevance:** a recommended game is relevant if the tag-set Jaccard with the
  query game is ≥ 0.25 (sharing one tag is not enough — almost every Steam game pair
  shares "indie" or "action"). Reports Precision, Recall, Hit rate, NDCG (ideal ranking
  computed over the whole catalog) and standard MAP @10.
* **Coverage / diversity:** uses every game as a query; reports catalog coverage,
  Gini of recommendation counts, and intra-list diversity (cosine).
* **Users (optional, `recommendations.csv`):** leave-one-out — from one game a user
  recommended, do the top-10 contain their other recommended games? Compared with random
  and most-popular baselines.

> The `evaluation_report.json` in this repo was produced by an earlier evaluator whose
> metrics could not distinguish the model from random recommendations. Re-run
> `python 03_evaluate.py` to regenerate it.

---

## 📌 Notes

* `embeddings.npy` may be excluded from GitHub due to size limits
* Can be regenerated using the embedding pipeline script

---

## 📈 Future Improvements

* ANN search (FAISS) if the catalog grows well beyond ~100k games
* Better LLM explanations with personalization
* User-based recommendations
* Multi-modal search (text + filters)

---

## 👨‍💻 Author

Built as part of an ML project showcasing:

* End-to-end system design
* NLP + embeddings
* Real-time recommendation engine

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!
