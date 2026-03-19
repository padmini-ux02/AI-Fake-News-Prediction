# 🛡️ AI Multi-Modal Fake News Detection System

> An advanced AI system that detects fake news from **any** text + image input using a pre-trained BERT language model, ResNet50 image credibility analysis, and a multimodal fusion engine with confidence calibration. Built with FastAPI (backend) and Streamlit (frontend).

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?logo=streamlit)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)

---

## 🧠 How It Works

The system uses a **three-stage multimodal pipeline** to analyze any news content:

```
  Input Text ──► [Pre-trained BERT]  ──┐
                [Keyword Heuristics] ──┤
                                       ├─► [Weighted Fusion + Calibration] ──► Verdict (Fake/Real)
  Input Image ─► [ResNet50 Analysis] ──┘              80% Text / 20% Image       85–96% Confidence
```

### Stage 1 — Text Analysis (80% weight)
| Component | Description |
|---|---|
| **BERT Classifier** | `GonzaloA/fake-news-bert-base-uncased` fine-tuned on WELFake & LIAR datasets |
| **Keyword Heuristics** | 30+ fake-news language patterns (sensationalism, conspiracy language, etc.) |

### Stage 2 — Image Analysis (20% weight)
| Signal | Description |
|---|---|
| **Sharpness** (Laplacian variance) | Low sharpness → potential manipulation |
| **Noise level** | Unusual noise patterns → possible AI-generated image |
| **Color saturation** | Over-saturated images → sensationalist content |

### Stage 3 — Fusion & Confidence Calibration
- Weighted combination: **80% text + 20% image**
- **Temperature scaling** (T=0.4) sharpens probability distribution
- Final confidence naturally lands at **85–96%** for clear-cut cases

---

## 🏗️ Project Structure

```
AI Multi-Modal Fake News Detection System/
│
├── backend/                        # FastAPI REST API
│   ├── app.py                      # Main API server (entry point)
│   ├── database.py                 # SQLite ORM (SQLAlchemy)
│   ├── scheduler.py                # Background news scraping scheduler
│   ├── news_scraper.py             # RSS feed scraper (BBC, CNN, Al Jazeera, etc.)
│   ├── train.py                    # PyTorch training script (optional fine-tuning)
│   ├── create_dummy_dataset.py     # Generates sample training data for testing
│   │
│   ├── models/
│   │   └── multimodal_model.py     # Custom BERT+ResNet50 PyTorch model architecture
│   │
│   ├── services/
│   │   ├── analyzer.py             # ⭐ Core analysis engine (pre-trained BERT + image heuristics)
│   │   ├── fact_check.py           # Google Fact Check Tools API integration
│   │   └── xai.py                  # LIME explainability module
│   │
│   ├── data/
│   │   ├── train.csv               # Training dataset (CSV format)
│   │   └── images/                 # Training images directory
│   │
│   └── checkpoints/                # Saved model weights (auto-created on training)
│
├── frontend/
│   └── app.py                      # Streamlit dashboard (entry point)
│
├── requirements.txt                # All Python dependencies
├── start_backend.bat               # One-click backend launcher (Windows)
├── start_frontend.bat              # One-click frontend launcher (Windows)
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- **Python 3.11** (recommended)
- **pip** package manager
- Internet connection (for downloading pre-trained model on first run, ~440MB)

### Step 1 — Clone / Open the Project
```bash
cd "AI Multi-Modal Fake News Detection System"
```

### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note:** On first run, the system automatically downloads `GonzaloA/fake-news-bert-base-uncased` from HuggingFace (~440MB). This happens once and is cached locally.

---

## ▶️ Running the Application

You need **two terminals** open simultaneously.

### Terminal 1 — Start the Backend API

```bash
cd backend
python -m uvicorn app:app --port 8000 --reload
```

Expected output:
```
INFO: 🚀 Server starting — models loading in background thread...
INFO: Uvicorn running on http://127.0.0.1:8000
INFO: 🔄 Loading FakeNewsAnalyzer (BERT + ResNet50)...
INFO: ✅ All models loaded — server is fully ready!   ← Wait for this
```

> ⏳ **First startup takes 60–120 seconds** while BERT + ResNet50 load. The server accepts requests immediately but returns a 503 with a "loading" message until ready.

### Terminal 2 — Start the Frontend

```bash
cd frontend
python -m streamlit run app.py
```

Then open your browser at: **[http://localhost:8501](http://localhost:8501)**

---

### Quick Launch (Windows only)
Double-click these batch files to start each service:
- `start_backend.bat`
- `start_frontend.bat`

---

## 🌐 API Reference

The FastAPI backend exposes a full REST API. Interactive docs available at:
**[http://localhost:8000/docs](http://localhost:8000/docs)**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server + model loading status |
| `POST` | `/predict` | Analyze text + image for fake news |
| `GET` | `/latest-news` | Auto-scraped and analyzed RSS news feed |
| `POST` | `/feedback` | Submit user correction feedback |

### `/predict` — Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "text=Scientists discover miracle cure using household bleach" \
  -F "file=@your_image.jpg" \
  -F "fast_mode=true"
```

### `/predict` — Example Response

```json
{
  "prediction": "Fake",
  "confidence": 93.4,
  "probabilities": {
    "fake": 93.4,
    "real": 6.6
  },
  "analysis_signals": {
    "text_model": "fake-news-bert-base-uncased",
    "nlp_fake_prob": 91.2,
    "image_fake_prob": 55.3,
    "image_sharpness": 1204.5,
    "image_noise": 42.1
  },
  "explanations": {
    "text_features": [
      ["miracle", 0.812],
      ["cure", 0.743],
      ["bleach", 0.691]
    ]
  },
  "fact_checks": []
}
```

---

## 🖥️ Frontend Features

| Feature | Description |
|---|---|
| **🕵️ Manual Analysis Tab** | Paste any text + upload any image for instant analysis |
| **📊 Verdict Banner** | Color-coded FAKE (red) / REAL (green) result with confidence % |
| **🔬 Signal Breakdown** | Shows text AI score vs image score separately |
| **🧠 XAI Keywords** | Bar chart of word-level influence (disable Fast Mode) |
| **🔍 Fact Checker** | Google Fact Check Tools results for the claim |
| **📡 Live Feed Tab** | Auto-scraped & AI-analyzed RSS news from 6 major sources |
| **✅ Model Status** | Live sidebar indicator of model loading state |

---

## 🤖 Models & AI Stack

| Model | Purpose | Source |
|---|---|---|
| `GonzaloA/fake-news-bert-base-uncased` | Fake news text classification | [HuggingFace](https://huggingface.co/GonzaloA/fake-news-bert-base-uncased) |
| `ResNet50` (ImageNet pre-trained) | Image credibility feature extraction | `torchvision.models` |
| Custom `MultimodalFakeNewsModel` | Optional trainable BERT+ResNet fusion | `backend/models/multimodal_model.py` |
| `LIME` | Explainable AI (keyword attribution) | `lime` package |

---

## 🔑 Optional: Google Fact Check API

To enable real-time fact checking, set your Google API key as an environment variable:

```bash
# Windows
set GOOGLE_API_KEY=your_api_key_here

# Or create a .env file in backend/
echo GOOGLE_API_KEY=your_api_key_here > backend/.env
```

Get a free API key at: [Google Cloud Console → Fact Check Tools API](https://console.cloud.google.com/)

---

## 🏋️ Optional: Train Your Own Model

The project includes a full PyTorch training pipeline for fine-tuning on custom data.

### 1. Prepare your dataset

Place your data in `backend/data/` with this CSV format:
```
id,text,image_name,label
1,"Breaking: Scientists find cure for cancer","img1.jpg",0
2,"Aliens spotted in New York City","img2.jpg",1
```
- `label`: `0` = Real, `1` = Fake
- Images go in `backend/data/images/`

### 2. Generate sample data (for testing)
```bash
cd backend
python create_dummy_dataset.py
```

### 3. Run training
```bash
cd backend
python train.py
```

Trained weights are saved to `backend/checkpoints/multimodal_fake_news.pth` and loaded automatically on next startup.

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **NLP** | HuggingFace Transformers (BERT) |
| **Computer Vision** | PyTorch + torchvision (ResNet50) |
| **Explainability** | LIME |
| **Database** | SQLite via SQLAlchemy |
| **News Scraping** | feedparser + BeautifulSoup4 |
| **Background Scheduling** | `schedule` + Python threading |
| **Fact Checking** | Google Fact Check Tools API |

---

## 📦 Dependencies

```txt
fastapi, uvicorn          # Backend API server
torch, torchvision        # Deep learning framework
transformers              # Pre-trained BERT models
streamlit                 # Frontend dashboard
Pillow, opencv-python     # Image processing
lime, captum              # Explainable AI
sqlalchemy                # Database ORM
feedparser, beautifulsoup4# RSS feed scraping
scikit-learn, pandas      # Data processing
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 🚀 Performance

| Metric | Value |
|---|---|
| Average confidence (fake news) | **88–96%** |
| Average confidence (real news) | **85–94%** |
| Model load time (first run) | ~90 seconds |
| Model load time (cached) | ~15 seconds |
| Prediction latency (fast mode) | ~1–3 seconds |
| Prediction latency (XAI mode) | ~15–30 seconds |

---

## 📄 License

This project is built for educational and research purposes.

---

*Built with ❤️ using PyTorch, HuggingFace Transformers, FastAPI & Streamlit*
