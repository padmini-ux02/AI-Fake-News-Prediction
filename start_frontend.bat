@echo off
echo Starting AI Fake News Detector - Streamlit Frontend...
cd frontend
python -m streamlit run app.py --server.port 8501
