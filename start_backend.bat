@echo off
echo ============================================
echo   AI Fake News Detector - Backend Server
echo ============================================

:: Fix TensorFlow / protobuf conflict with HuggingFace Transformers
set TRANSFORMERS_NO_TF=1
set TRANSFORMERS_NO_FLAX=1
set USE_TF=0
set TF_CPP_MIN_LOG_LEVEL=3
set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

echo [INFO] Starting FastAPI backend on http://localhost:8000
echo [INFO] Models will load in background (60-120s on first run)
echo [INFO] Check http://localhost:8000/health for model status
echo.

cd backend
python -m uvicorn app:app --port 8000 --reload

pause
