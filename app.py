import streamlit as st # type: ignore
import numpy as np
from PIL import Image
import io
import os
import tempfile
import base64
import json
import librosa # type: ignore
import soundfile as sf # type: ignore
from groq import Groq # type: ignore
from detector import PotholeDetector
from utils import draw_results, severity_color, get_summary_stats

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Neural Road Diagnostics",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Inter:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0c10;
    color: #e2e8f0;
  }

  .main { background: #0a0c10; }

  h1, h2, h3 {
    font-family: 'Orbitron', monospace !important;
    letter-spacing: 0.05em;
  }

  .hero-title {
    font-family: 'Orbitron', monospace;
    font-size: 2.6rem;
    font-weight: 900;
    background: linear-gradient(135deg, #00d4ff, #7b2fff, #ff6b35);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 0.2rem;
  }

  .hero-sub {
    font-family: 'Share Tech Mono', monospace;
    color: #64748b;
    font-size: 0.9rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 2rem;
  }

  .metric-card {
    background: linear-gradient(135deg, #111827, #1e293b);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    box-shadow: 0 4px 24px rgba(0, 212, 255, 0.07);
    transition: all 0.3s ease;
  }

  .metric-card:hover {
    border-color: #00d4ff44;
    box-shadow: 0 4px 32px rgba(0, 212, 255, 0.18);
    transform: translateY(-2px);
  }

  .metric-value {
    font-family: 'Orbitron', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #00d4ff;
    line-height: 1;
  }

  .metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #64748b;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.3rem;
  }

  .severity-badge {
    display: inline-block;
    padding: 0.25rem 0.8rem;
    border-radius: 999px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }

  .severity-low    { background: #052e16; color: #4ade80; border: 1px solid #166534; }
  .severity-medium { background: #1c1917; color: #fb923c; border: 1px solid #9a3412; }
  .severity-high   { background: #1f0000; color: #f87171; border: 1px solid #991b1b; }

  .pothole-row {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
  }

  .stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #7c3aed);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Orbitron', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    padding: 0.6rem 1.5rem;
    font-weight: 700;
    transition: all 0.3s ease;
  }

  .stButton > button:hover {
    box-shadow: 0 0 24px rgba(0, 212, 255, 0.4);
    transform: translateY(-1px);
  }

  .voice-box {
    background: #0f172a;
    border: 1px dashed #1e3a5f;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82rem;
    color: #7dd3fc;
    margin-top: 0.5rem;
  }

  .section-header {
    font-family: 'Orbitron', monospace;
    font-size: 0.85rem;
    color: #475569;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
  }

  div[data-testid="stFileUploader"] {
    background: #0f172a;
    border: 2px dashed #1e3a5f;
    border-radius: 12px;
    padding: 1rem;
  }

  .stAlert { border-radius: 10px; }

  .footer-mono {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    color: #334155;
    text-align: center;
    margin-top: 3rem;
    letter-spacing: 0.1em;
  }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.4rem;">⚙️ CONFIG</div>', unsafe_allow_html=True)
    st.markdown("---")

    groq_key = st.text_input("🔑 Groq API Key", type="password", placeholder="gsk_...")
    anthropic_key = st.text_input("🔑 Anthropic API Key", type="password", placeholder="sk-ant-...")

    st.markdown("---")
    st.markdown('<div class="section-header">Detection Settings</div>', unsafe_allow_html=True)

    confidence_threshold = st.slider("Confidence Threshold", 0.1, 0.9, 0.4, 0.05)
    min_pothole_area = st.slider("Min Pothole Area (px²)", 500, 5000, 1500, 100)
    show_grid = st.toggle("Show Analysis Grid", value=False)

    st.markdown("---")
    st.markdown('<div class="section-header">Voice Input</div>', unsafe_allow_html=True)
    enable_voice = st.toggle("Enable Voice Commands", value=True)

    st.markdown('<div class="footer-mono">Neural Road Diagnostics v1.0<br>Powered by Claude + Groq</div>', unsafe_allow_html=True)

# ─── Main Header ─────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🛣️ Neural Road Diagnostics</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Computer Vision · Pothole Detection · LLM Analysis</div>', unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📸 Image Analysis", "🎙️ Voice Command", "📊 Reports"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE ANALYSIS
# ═══════════════════════════════════════════════════════════════════
with tab1:
    col_upload, col_results = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown('<div class="section-header">Upload Road Image</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Drop a road image here",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Input Image", use_container_width=True)

            analyze_btn = st.button("🔍 ANALYZE ROAD", use_container_width=True)

            if analyze_btn:
                if not anthropic_key:
                    st.error("⚠️ Please enter your Anthropic API Key in the sidebar.")
                else:
                    with st.spinner("Running neural detection pipeline..."):
                        detector = PotholeDetector(anthropic_key, confidence_threshold, min_pothole_area)
                        results = detector.analyze(image)
                        st.session_state["results"] = results
                        st.session_state["original_image"] = image

    with col_results:
        st.markdown('<div class="section-header">Detection Results</div>', unsafe_allow_html=True)

        if "results" in st.session_state:
            results = st.session_state["results"]
            orig_img = st.session_state["original_image"]

            # Draw bounding boxes
            annotated = draw_results(orig_img.copy(), results["detections"])
            st.image(annotated, caption="Annotated Output", use_container_width=True)

            # Metrics row
            m1, m2, m3 = st.columns(3)
            stats = get_summary_stats(results["detections"])

            with m1:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-value">{stats['count']}</div>
                  <div class="metric-label">Potholes Detected</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                color = {"Low": "#4ade80", "Medium": "#fb923c", "High": "#f87171"}.get(stats['dominant_severity'], "#94a3b8")
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-value" style="color:{color}; font-size:1.6rem;">{stats['dominant_severity']}</div>
                  <div class="metric-label">Overall Severity</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-value">{stats['avg_confidence']:.0%}</div>
                  <div class="metric-label">Avg Confidence</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">Individual Detections</div>', unsafe_allow_html=True)

            for i, det in enumerate(results["detections"]):
                sev = det["severity"]
                sev_class = f"severity-{sev.lower()}"
                x, y, w, h = det["bbox"]
                st.markdown(f"""
                <div class="pothole-row">
                  <span>#{i+1} &nbsp; <b>Pothole</b></span>
                  <span>📍 ({x}, {y}) &nbsp; {w}×{h}px</span>
                  <span>Conf: {det['confidence']:.1%}</span>
                  <span class="severity-badge {sev_class}">{sev}</span>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">LLM Road Assessment</div>', unsafe_allow_html=True)
            st.info(results.get("llm_assessment", "No assessment available."))

        else:
            st.markdown("""
            <div style="text-align:center; padding:4rem 2rem; color:#334155;">
              <div style="font-size:3rem;">🛣️</div>
              <div style="font-family:'Share Tech Mono',monospace; font-size:0.85rem; margin-top:1rem; letter-spacing:0.1em;">
                AWAITING IMAGE INPUT<br><br>Upload a road image and click Analyze
              </div>
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# TAB 2 — VOICE COMMAND (Groq Whisper)
# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Voice-Activated Analysis</div>', unsafe_allow_html=True)

    if not enable_voice:
        st.warning("Enable Voice Commands in the sidebar to use this feature.")
    else:
        st.markdown("""
        <div class="voice-box">
          🎙️ Record your voice command and the system will transcribe it using <b>Groq Whisper</b>.<br><br>
          Example commands:<br>
          &nbsp;&nbsp;• "Analyze the road image for potholes"<br>
          &nbsp;&nbsp;• "What is the severity of the road damage?"<br>
          &nbsp;&nbsp;• "How many potholes were detected?"
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        audio_file = st.file_uploader(
            "Upload audio recording (.wav / .mp3 / .m4a)",
            type=["wav", "mp3", "m4a", "ogg"],
            key="audio_upload"
        )

        if audio_file:
            st.audio(audio_file)
            transcribe_btn = st.button("🎙️ TRANSCRIBE WITH WHISPER")

            if transcribe_btn:
                if not groq_key:
                    st.error("⚠️ Enter your Groq API Key in the sidebar.")
                else:
                    with st.spinner("Transcribing with Groq Whisper..."):
                        try:
                            # Load with librosa for preprocessing
                            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                                tmp.write(audio_file.read())
                                tmp_path = tmp.name

                            y, sr = librosa.load(tmp_path, sr=16000, mono=True)
                            # Normalize
                            y = librosa.util.normalize(y)

                            processed_path = tmp_path.replace(".wav", "_processed.wav")
                            sf.write(processed_path, y, sr)

                            client = Groq(api_key=groq_key)
                            with open(processed_path, "rb") as f:
                                transcription = client.audio.transcriptions.create(
                                    file=("audio.wav", f, "audio/wav"),
                                    model="whisper-large-v3",
                                    response_format="verbose_json",
                                    language="en"
                                )

                            transcript_text = transcription.text
                            st.session_state["voice_transcript"] = transcript_text

                            os.unlink(tmp_path)
                            os.unlink(processed_path)

                        except Exception as e:
                            st.error(f"Transcription error: {e}")

            if "voice_transcript" in st.session_state:
                st.markdown('<div class="section-header">Transcription Output</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="voice-box">
                  📝 <b>Transcript:</b><br><br>{st.session_state['voice_transcript']}
                </div>""", unsafe_allow_html=True)

                # If results exist, answer voice query about them
                if "results" in st.session_state and anthropic_key:
                    answer_btn = st.button("🤖 Answer Voice Query with AI")
                    if answer_btn:
                        with st.spinner("Processing with Claude..."):
                            import anthropic # type: ignore
                            client_ant = anthropic.Anthropic(api_key=anthropic_key)
                            results_summary = json.dumps(st.session_state["results"], indent=2)
                            response = client_ant.messages.create(
                                model="claude-opus-4-5",
                                max_tokens=400,
                                messages=[{
                                    "role": "user",
                                    "content": f"Road analysis results:\n{results_summary}\n\nUser asked: {st.session_state['voice_transcript']}\n\nAnswer concisely."
                                }]
                            )
                            st.success(response.content[0].text)

# ═══════════════════════════════════════════════════════════════════
# TAB 3 — REPORTS
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Analysis Report</div>', unsafe_allow_html=True)

    if "results" not in st.session_state:
        st.markdown("""
        <div style="text-align:center; padding:3rem; color:#334155; font-family:'Share Tech Mono',monospace; font-size:0.85rem; letter-spacing:0.1em;">
          NO DATA · Run an analysis first
        </div>""", unsafe_allow_html=True)
    else:
        results = st.session_state["results"]
        stats = get_summary_stats(results["detections"])

        # Severity breakdown chart
        sev_counts = {"Low": 0, "Medium": 0, "High": 0}
        for d in results["detections"]:
            sev_counts[d["severity"]] = sev_counts.get(d["severity"], 0) + 1

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-header">Severity Breakdown</div>', unsafe_allow_html=True)
            for sev, count in sev_counts.items():
                pct = (count / max(stats["count"], 1)) * 100
                color = {"Low": "#4ade80", "Medium": "#fb923c", "High": "#f87171"}[sev]
                st.markdown(f"""
                <div style="margin-bottom:0.8rem;">
                  <div style="display:flex; justify-content:space-between; font-family:'Share Tech Mono',monospace; font-size:0.78rem; margin-bottom:0.2rem;">
                    <span style="color:{color};">{sev}</span><span>{count} potholes</span>
                  </div>
                  <div style="background:#1e293b; border-radius:4px; height:8px;">
                    <div style="background:{color}; width:{pct}%; height:8px; border-radius:4px; transition:all 0.5s;"></div>
                  </div>
                </div>""", unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="section-header">Road Health Score</div>', unsafe_allow_html=True)
            # Score: 100 - (High*20 + Medium*10 + Low*5), floored at 0
            score = max(0, 100 - (sev_counts["High"]*20 + sev_counts["Medium"]*10 + sev_counts["Low"]*5))
            score_color = "#4ade80" if score >= 70 else "#fb923c" if score >= 40 else "#f87171"
            st.markdown(f"""
            <div class="metric-card" style="padding:2rem;">
              <div class="metric-value" style="font-size:3.5rem; color:{score_color};">{score}</div>
              <div class="metric-label">/ 100 — Road Health Score</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Raw Detection Data</div>', unsafe_allow_html=True)

        report_data = {
            "summary": stats,
            "severity_breakdown": sev_counts,
            "road_health_score": score,
            "detections": results["detections"],
            "llm_assessment": results.get("llm_assessment", "")
        }

        st.download_button(
            label="⬇️ DOWNLOAD JSON REPORT",
            data=json.dumps(report_data, indent=2),
            file_name="road_diagnostics_report.json",
            mime="application/json",
        )

        with st.expander("View Raw JSON"):
            st.json(report_data)

st.markdown('<div class="footer-mono">Neural Road Diagnostics · Built with Streamlit + Claude Vision + Groq Whisper · Computer Vision Project</div>', unsafe_allow_html=True)