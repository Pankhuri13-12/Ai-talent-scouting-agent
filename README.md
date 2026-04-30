# 🤖 AI Talent Scouting & Engagement Agent
AI-powered talent scouting agent using NLP and embeddings

## 🚀 Overview

This project builds an **AI agent** that automates recruitment by:

* Parsing Job Descriptions (JD)
* Matching candidates using embeddings
* Simulating recruiter conversations
* Ranking candidates based on Match Score & Interest Score

---

## ⚙️ Tech Stack

* Python
* Streamlit
* Sentence Transformers (MiniLM)
* Scikit-learn
* Google Gemini API

---

## 🧠 How It Works

1. JD is parsed to extract role, skills, and experience
2. Candidates are matched using semantic similarity
3. Agent assigns intent (high / medium / low)
4. Simulated chat evaluates candidate interest
5. Final ranking is generated

---

## 📊 Scoring

* **Match Score** → similarity between JD & candidate
* **Interest Score** → based on chat responses
* **Final Score** = 0.6 × Match + 0.4 × Interest

---

## 🚀 Run Locally

```bash id="run1"
git clone https://github.com/your-username/ai-talent-scouting-agent.git
cd ai-talent-scouting-agent
pip install -r requirements.txt
streamlit run app.py
```

---

## 🌐 Live Demo

👉 [(https://huggingface.co/spaces/PankhuriSharma9795/AI-talent-scouting-Agent)]

---

## 📌 Input / Output

* **Input:** Job Description (text)
* **Output:** Top 5 candidates with:

  * Match Score
  * Interest Score
  * Final Ranking
  * Explanation
  * Simulated chat

---

## 👩‍💻 Author

Pankhuri Sharma
