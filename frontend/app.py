import streamlit as st
import requests
import pandas as pd

BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="AI Fake News Detection",
    layout="wide",
    page_icon="🕵️",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: #0f1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3d);
        border-radius: 12px; padding: 18px 24px; margin: 8px 0;
        border: 1px solid #2e3352;
    }
    .signal-bar { height: 8px; border-radius: 4px; margin-top: 4px; }
    .fake-color { color: #ff4b6e !important; }
    .real-color { color: #00d4a4 !important; }
    .badge-fake {
        background: #ff4b6e22; color: #ff4b6e;
        border: 1px solid #ff4b6e; border-radius: 6px;
        padding: 4px 12px; font-weight: bold; font-size: 1.1em;
    }
    .badge-real {
        background: #00d4a422; color: #00d4a4;
        border: 1px solid #00d4a4; border-radius: 6px;
        padding: 4px 12px; font-weight: bold; font-size: 1.1em;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
st.sidebar.header("🧠 System Architecture")
st.sidebar.info("""
**Text Analysis**
- 🤖 Pre-trained BERT (WELFake dataset)
- 📝 Keyword heuristics

**Image Analysis**
- 🖼️ ResNet50 credibility scoring
- 🔍 Sharpness, noise & saturation

**Fusion & Calibration**
- ⚖️ 80% text / 20% image weighted
- 📊 Temperature-scaled confidence

**Works on ANY input** — no limitations
""")

fast_mode = st.sidebar.checkbox(
    "🚀 Fast Mode (skip XAI)",
    value=True,
    help="Disables slow Explainable AI keywords for instant results"
)

# Live model status in sidebar
try:
    health = requests.get(f"{BACKEND_URL}/health", timeout=3).json()
    if health["model_ready"]:
        st.sidebar.success("✅ AI Engine: Ready")
    elif health["model_loading"]:
        st.sidebar.warning("⏳ AI Engine: Loading...")
    else:
        st.sidebar.error(f"❌ Engine Error: {health.get('model_load_error','Unknown')}")
except Exception:
    st.sidebar.error("❌ Backend: Not connected")

# ── Header ──────────────────────────────────────────────────────────────────────
st.title("🛡️ AI Multi-Modal Fake News Detection")
st.markdown("Analyze **any** news headline or article — enter your own text and image below.")
st.divider()

tab_manual, tab_live = st.tabs(["🕵️ Manual Analysis", "📡 Live Automatic Feed"])

# ── Tab 1: Manual Analysis ──────────────────────────────────────────────────────
with tab_manual:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.subheader("📥 Input")
        news_text = st.text_area(
            "News Headline or Article:",
            height=160,
            placeholder=(
                "Paste any headline or article text — e.g.,\n"
                "'Scientists discover cure for cancer using household items'\n"
                "OR a genuine Reuters/BBC article excerpt."
            )
        )
        uploaded_image = st.file_uploader(
            "Upload any related image:",
            type=["jpg", "png", "jpeg"],
            help="Upload any image related (or unrelated) to the claim."
        )
        analyze_btn = st.button(
            "🔍 Analyze Credibility",
            use_container_width=True,
            type="primary"
        )

    with col_out:
        st.subheader("📊 Results")

        if analyze_btn:
            if not news_text.strip():
                st.error("Please enter some news text to analyze.")
                st.stop()
            if not uploaded_image:
                st.error("Please upload an image (any image related to the claim).")
                st.stop()

            # Check model readiness
            try:
                health = requests.get(f"{BACKEND_URL}/health", timeout=5).json()
                if not health.get("model_ready", False):
                    if health.get("model_load_error"):
                        st.error(f"❌ Engine failed: {health['model_load_error']}")
                    else:
                        st.warning(
                            "⏳ **Models are still loading...** "
                            "BERT + ResNet50 take 1-2 minutes on first startup. "
                            "Please wait and try again!"
                        )
                    st.stop()
            except requests.exceptions.ConnectionError:
                st.error(
                    "❌ **Backend not running!**\n\n"
                    "Open a terminal and run:\n"
                    "```\ncd backend\npython -m uvicorn app:app --port 8000\n```"
                )
                st.stop()

            with st.spinner("🧠 Analyzing text + image with AI... (~2-5s)"):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/predict",
                        files={"file": uploaded_image.getvalue()},
                        data={"text": news_text, "fast_mode": str(fast_mode).lower()},
                        timeout=60
                    )
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to backend on port 8000.")
                    st.stop()
                except Exception as e:
                    st.error(f"Request error: {e}")
                    st.stop()

            if response.status_code == 503:
                st.warning(f"⏳ {response.json().get('detail', 'Model loading...')}")
                st.stop()
            elif response.status_code != 200:
                st.error(f"Backend error ({response.status_code}): {response.text}")
                st.stop()

            data = response.json()
            prediction = data["prediction"]
            confidence = data["confidence"]
            probs = data["probabilities"]
            signals = data.get("analysis_signals", {})
            features = data.get("explanations", {}).get("text_features", [])
            fact_checks = data.get("fact_checks", [])

            # ── Verdict Banner ──
            if prediction == "Fake":
                st.markdown(f"""
                <div class="metric-card" style="border-color:#ff4b6e;">
                  <span class="badge-fake">🚨 It is Fake</span>
                  <h2 class="fake-color" style="margin:8px 0;">{confidence:.1f}% Confidence</h2>
                  <p style="color:#aaa;margin:0;">This content shows <b>strong indicators of misinformation</b>.</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card" style="border-color:#00d4a4;">
                  <span class="badge-real">✅ It is Real</span>
                  <h2 class="real-color" style="margin:8px 0;">{confidence:.1f}% Confidence</h2>
                  <p style="color:#aaa;margin:0;">This content appears to be <b>credible and factual</b>.</p>
                </div>""", unsafe_allow_html=True)

            # ── Probability Bars ──
            st.write("#### 📈 Probability Breakdown")
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Fake Probability", f"{probs['fake']:.1f}%")
                st.progress(probs['fake'] / 100)
            with c2:
                st.metric("Real Probability", f"{probs['real']:.1f}%")
                st.progress(probs['real'] / 100)

            # ── Signal Analysis ──
            if signals:
                st.write("#### 🔬 Multimodal Signal Analysis")
                s1, s2, s3 = st.columns(3)
                with s1:
                    st.metric(
                        "Text AI Score (Fake%)",
                        f"{signals.get('nlp_fake_prob', 0):.1f}%",
                        help="Pre-trained BERT fake news classifier score"
                    )
                with s2:
                    st.metric(
                        "Image Score (Fake%)",
                        f"{signals.get('image_fake_prob', 0):.1f}%",
                        help="Image credibility analysis (sharpness, noise, saturation)"
                    )
                with s3:
                    st.metric(
                        "Model Used",
                        signals.get("text_model", "heuristic").split("/")[-1],
                        help="The NLP model used for text classification"
                    )

            st.divider()
            st.image(uploaded_image, caption="📷 Uploaded Image", use_column_width=True)

            # ── XAI Keywords ──
            if not fast_mode and features:
                st.write("#### 🧠 Explainable AI — Keyword Influence")
                df = pd.DataFrame(features, columns=["Word", "Influence"])
                df["Influence"] = pd.to_numeric(df["Influence"], errors="coerce")
                df = df.sort_values("Influence", ascending=False).set_index("Word")
                st.bar_chart(df)
            elif fast_mode and features:
                st.info("💡 Switch off **Fast Mode** in the sidebar to see keyword-level XAI explanations.")

            # ── Fact Checks ──
            st.write("#### 🔍 Fact Checker Results")
            if fact_checks:
                for fc in fact_checks:
                    with st.expander(f"📌 {fc.get('claim', 'Claim')}"):
                        st.write(f"- **Publisher:** {fc.get('reviewer', 'Unknown')}")
                        st.write(f"- **Rating:** **{fc.get('rating', 'Unknown')}**")
                        if fc.get("url"):
                            st.write(f"- [View Source]({fc['url']})")
            else:
                st.info("No matching fact checks found in verified databases.")


# ── Tab 2: Live Feed ─────────────────────────────────────────────────────────────
with tab_live:
    st.subheader("📡 Live Automated News Feed")
    st.write(
        "The system scrapes RSS feeds (BBC, CNN, Al Jazeera, etc.), runs them through "
        "the multimodal AI engine automatically, and flags fake news in real-time."
    )

    _, col_refresh = st.columns([8, 2])
    with col_refresh:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()

    try:
        res = requests.get(f"{BACKEND_URL}/latest-news", timeout=30)
        if res.status_code == 200:
            news_items = res.json()
            if not news_items:
                st.info(
                    "No news collected yet. The background AI job may be scraping right now — "
                    "check back in a few minutes."
                )
            else:
                for item in news_items:
                    label = item["prediction"].upper()
                    icon = "🚨" if item["prediction"] == "Fake" else "✅"
                    with st.expander(f"{icon} [{label}] {item['title']}"):
                        img_col, txt_col = st.columns([1, 2])
                        with img_col:
                            if item.get("image_url"):
                                st.image(item["image_url"], use_column_width=True)
                            else:
                                st.caption("[No Image]")
                        with txt_col:
                            color = "red" if item["prediction"] == "Fake" else "green"
                            st.markdown(
                                f"### :{color}[**{item['prediction']}**]  "
                                f"({item['confidence']:.1f}% confidence)"
                            )
                            if item.get("fact_check_rating"):
                                st.write(f"**Fact Checked:** {item['fact_check_rating']}")
                            st.write(f"[Read Original Source]({item['url']})")
                            st.caption(f"Analyzed at: {item['published_at']}")
        else:
            st.error("Could not fetch live feed from backend.")
    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Could not fetch the live feed. Start the backend:\n"
            "```\ncd backend\npython -m uvicorn app:app --port 8000\n```"
        )
