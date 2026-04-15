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
* **ML/NLP:** SentenceTransformers (mpnet-base)
* **Similarity:** Cosine similarity / dot product
* **LLM:** Gemini API (for explanations + query refinement)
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
llm_utils.py           # LLM integration (Gemini)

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
python app.py
```

---

## 🔑 Environment Variables

Create a `.env` file or set in environment:

```
GEMINI_API_KEY=your_api_key
```

---

## 📌 Notes

* `embeddings.npy` may be excluded from GitHub due to size limits
* Can be regenerated using the embedding pipeline script

---

## 📈 Future Improvements

* ANN search (FAISS) for faster retrieval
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
