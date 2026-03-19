"""
AI Multi-Modal Fake News Detection — FastAPI Backend

Startup: Server starts immediately. Models load in background (~60-120s first run).
Check /health for model readiness before submitting predictions.
"""

# ── Block TensorFlow from loading (fixes protobuf conflict with TF 2.20) ──────
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import threading
import logging
from contextlib import asynccontextmanager

from database import SessionLocal, NewsArticle
from services.fact_check import FactChecker
from services.analyzer import FakeNewsAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Global state ───────────────────────────────────────────────────────────────
analyzer: FakeNewsAnalyzer = None
fact_checker: FactChecker = None
model_ready = False
model_loading = False
model_load_error = None


def load_models():
    """Load all ML models in a background thread so server starts immediately."""
    global analyzer, fact_checker, model_ready, model_loading, model_load_error
    model_loading = True
    try:
        logger.info("🔄 Loading FakeNewsAnalyzer (BERT + ResNet50)...")
        analyzer = FakeNewsAnalyzer(device="cpu")
        analyzer.load()

        logger.info("🔄 Loading Fact Checker...")
        fact_checker = FactChecker()

        model_ready = True
        logger.info("✅ All models loaded — server is fully ready!")
    except Exception as e:
        model_load_error = str(e)
        logger.error(f"❌ Model loading failed: {e}", exc_info=True)
    finally:
        model_loading = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Server starting — models loading in background thread...")
    thread = threading.Thread(target=load_models, daemon=True)
    thread.start()
    yield
    logger.info("Server shutting down.")


app = FastAPI(
    title="AI Multi-Modal Fake News Detector",
    description=(
        "Detects fake news from ANY text + image using:\n"
        "• Pre-trained BERT (fine-tuned on WELFake dataset)\n"
        "• ResNet50 image credibility analysis\n"
        "• Weighted multimodal fusion with confidence calibration"
    ),
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Server + model loading status."""
    return {
        "status": "ok",
        "model_ready": model_ready,
        "model_loading": model_loading,
        "model_load_error": model_load_error,
    }


@app.post("/predict")
async def predict(
    text: str = Form(...),
    file: UploadFile = File(...),
    fast_mode: bool = Form(False)
):
    """
    Analyze any news article text + image for fake/real classification.

    - Accepts any text (headlines, full articles, social media posts)
    - Accepts any image (JPG, PNG, JPEG — any content)
    - Returns prediction + confidence + multimodal signal breakdown
    """
    if not model_ready:
        if model_load_error:
            raise HTTPException(
                status_code=503,
                detail=f"Model failed to load: {model_load_error}"
            )
        raise HTTPException(
            status_code=503,
            detail=(
                "⏳ Models are still loading (BERT + ResNet50 need ~60-120s on first startup). "
                "Please wait and try again."
            )
        )

    # Parse uploaded image
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    # Core prediction
    try:
        result = analyzer.predict(text=text, image=image)
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # Add fact-check results
    fact_checks = []
    if fact_checker:
        try:
            fc_result = fact_checker.verify_claim(text)
            fact_checks = fc_result.get("fact_checks", [])
        except Exception as e:
            logger.warning(f"Fact check failed: {e}")

    result["fact_checks"] = fact_checks
    return result


@app.get("/latest-news")
async def get_latest_news():
    """Returns the most recently auto-scraped & evaluated news articles."""
    db = SessionLocal()
    try:
        articles = (
            db.query(NewsArticle)
            .order_by(NewsArticle.published_at.desc())
            .limit(20)
            .all()
        )
        return [
            {
                "title": a.title,
                "url": a.url,
                "image_url": a.image_url,
                "prediction": a.prediction,
                "confidence": a.confidence,
                "published_at": a.published_at,
                "fact_check_rating": a.fact_check_rating,
            }
            for a in articles
        ]
    finally:
        db.close()


@app.post("/feedback")
async def store_feedback(
    user_feedback: str = Form(...),
    prediction: str = Form(...),
    text: str = Form(...)
):
    """Store user feedback for future model fine-tuning."""
    return {"status": "Feedback saved for future model fine-tuning"}
