import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import json
from datetime import datetime

st.set_page_config(page_title="SENTINEL", page_icon="🛡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #080c14; color: #d0dae8; }
.stTabs [data-baseweb="tab-list"] { background: #0c1220; border-bottom: 1px solid #1c2d4a; gap: 4px; }
.stTabs [data-baseweb="tab"] { color: #4a6a8a; font-family: 'Share Tech Mono', monospace; font-size: 0.82rem; letter-spacing: 1px; }
.stTabs [aria-selected="true"] { color: #00c8f0 !important; border-bottom: 2px solid #00c8f0 !important; }
.stButton button { background: #0d1f3c; border: 1px solid #00c8f0; color: #00c8f0; font-family: 'Share Tech Mono', monospace; letter-spacing: 1px; }
.stButton button:hover { background: #00c8f0; color: #080c14; }
div[data-testid="stMetric"] { background: #0c1624; border: 1px solid #1a2d45; border-radius: 6px; padding: 12px 16px; }
.stDataFrame { background: #0c1624; }

.hdr { font-family: 'Share Tech Mono', monospace; font-size: 2rem; color: #00c8f0; letter-spacing: 5px; text-shadow: 0 0 24px rgba(0,200,240,0.4); }
.sub { font-family: 'DM Sans', sans-serif; font-size: 0.78rem; color: #3a5a7a; letter-spacing: 3px; margin-bottom: 1.5rem; }
.card { background: #0c1624; border: 1px solid #1a2d45; border-radius: 8px; padding: 1rem 1.2rem; margin: 4px 0; }
.step { border-left: 3px solid #00c8f0; padding: 6px 12px; margin: 4px 0; background: #0c1624; border-radius: 0 6px 6px 0; font-family: 'Share Tech Mono', monospace; font-size: 0.82rem; color: #a0bcd0; }
.pill { display: inline-block; background: #0d2040; border: 1px solid #1a4060; color: #00c8f0; border-radius: 10px; padding: 2px 10px; font-size: 0.78rem; margin: 2px; font-family: 'Share Tech Mono', monospace; }
.banner-critical { background: #1a0808; border: 2px solid #ff3333; border-radius: 8px; padding: 1rem 1.4rem; }
.banner-warning  { background: #1a1208; border: 2px solid #ffaa00; border-radius: 8px; padding: 1rem 1.4rem; }
.banner-info     { background: #081a10; border: 2px solid #00cc66; border-radius: 8px; padding: 1rem 1.4rem; }
.sev-critical { color: #ff3333; font-family: 'Share Tech Mono', monospace; font-size: 1.3rem; letter-spacing: 2px; }
.sev-warning  { color: #ffaa00; font-family: 'Share Tech Mono', monospace; font-size: 1.3rem; letter-spacing: 2px; }
.sev-info     { color: #00cc66; font-family: 'Share Tech Mono', monospace; font-size: 1.3rem; letter-spacing: 2px; }
</style>
""", unsafe_allow_html=True)

PLOTLY_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="#080c14",
    plot_bgcolor="#0c1624",
    font_color="#a0bcd0",
    margin=dict(l=40, r=20, t=40, b=40),
)


@st.cache_resource(show_spinner="Booting SENTINEL...")
def boot():
    from utils.common import cfg, patch_torch, mkdirs
    patch_torch()
    config = cfg()
    mkdirs(config)
    return config


@st.cache_resource(show_spinner="Loading vision module...")
def get_vision(_config):
    from vision.inference import VisionModule
    return VisionModule(_config)


@st.cache_resource(show_spinner="Loading knowledge base...")
def get_kb(_config):
    from knowledge_store.rag import KnowledgeBase
    kb = KnowledgeBase(_config)
    if not kb.ready:
        kb.build()
    return kb


@st.cache_resource(show_spinner="Loading forecaster...")
def get_forecaster(_config):
    from forecasting.forecaster import Forecaster
    return Forecaster(_config)


@st.cache_resource(show_spinner="Loading reasoning engine...")
def get_reasoner(_config):
    from reasoning.engine import ReasoningEngine
    return ReasoningEngine(_config)


def sidebar(config):
    with st.sidebar:
        st.markdown('<div class="hdr" style="font-size:1.4rem">🛡 SENTINEL</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub" style="font-size:0.72rem">OFFLINE DECISION INTELLIGENCE</div>', unsafe_allow_html=True)
        st.divider()

        try:
            import requests
            ollama_up = requests.get(config["reasoning"]["host"] + "/api/tags", timeout=1).status_code == 200
        except:
            ollama_up = False

        fc = get_forecaster(config)
        kb = get_kb(config)

        st.markdown("**Module Status**")
        st.markdown(f"{'🟢' if Path(config['paths']['yolo_weights']).exists() else '🟡'} Vision (YOLOv8)")
        st.markdown(f"{'🟢' if fc.ready else '🟡'} Forecaster (Prophet)")
        st.markdown(f"{'🟢' if kb.ready else '🟡'} Knowledge Base (FAISS)")
        st.markdown(f"{'🟢' if ollama_up else '🔴'} LLM (Ollama/{config['reasoning']['model']})")
        if not ollama_up:
            st.caption("▸ `ollama serve`\n▸ `ollama pull llama3`")

        st.divider()
        st.caption(f"MUJ DS4270 · Major Project")
        st.caption(f"Kaustubh Ghale · 229309086")
        st.caption(f"Supervisor: Dr. Shweta Redkar")
        st.caption(datetime.now().strftime("%d %b %Y  %H:%M"))


def tab_overview():
    st.markdown("### System Architecture")
    cols = st.columns(4)
    mods = [
        ("👁  PERCEPTION",   "YOLOv8n · NEU Dataset\n6-class defect detection", "#00c8f0"),
        ("📈  FORECASTING",  "Prophet · NASA CMAPSS\nRUL prediction & risk", "#00e0a0"),
        ("📚  KNOWLEDGE",    "FAISS · RAG pipeline\nIndustrial SOP retrieval", "#f0c000"),
        ("🧠  REASONING",   "Llama3 + Symbolic Rules\nNeuro-symbolic decisions", "#f06060"),
    ]
    for col, (name, desc, color) in zip(cols, mods):
        with col:
            st.markdown(
                f'<div class="card" style="border-color:{color}44;min-height:100px;">'
                f'<div style="color:{color};font-family:Share Tech Mono,monospace;font-size:0.9rem">{name}</div>'
                f'<div style="color:#4a7090;font-size:0.8rem;white-space:pre-line;margin-top:6px">{desc}</div>'
                f'</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Pipeline")
    st.code("""
  Images ──► PERCEPTION (YOLOv8) ──────────────┐
  Sensors ─► FORECASTING (Prophet) ─────────────┤──► REASONING ENGINE ──► DECISION
  Docs ────► KNOWLEDGE BASE (FAISS + RAG) ──────┘    (Llama3 + Rules)     + AUDIT
    """, language=None)

    st.markdown("---")
    st.markdown("### Evaluation Targets")
    df = pd.DataFrame({
        "Module": ["Vision (YOLOv8)", "Forecasting (Prophet)", "Knowledge (FAISS)", "Reasoning"],
        "Metric": ["mAP50", "RMSE / MAPE", "Precision@K", "Decision Accuracy"],
        "Target": ["> 0.85", "MAPE < 15%", "P@4 > 0.80", "> 90%"],
    })
    st.dataframe(df, hide_index=True, use_container_width=True)


def tab_perception(config):
    st.markdown("### 👁 Visual Defect Detection")
    st.caption("YOLOv8n trained on NEU Surface Defect Database — 6 classes")

    uploaded = st.file_uploader("Upload inspection image", type=["jpg", "jpeg", "png"])
    if not uploaded:
        st.info("Upload a surface inspection image (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches)")
        return

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(uploaded, caption="Input", use_container_width=True)

    with col2:
        with st.spinner("Running detection..."):
            vm = get_vision(config)
            result = vm.predict_dict(uploaded.read())
            st.session_state["vision"] = result

        if result["defect_found"]:
            st.error(f"⚠ **{result['dominant_defect'].replace('_', ' ').title()}** detected")
        else:
            st.success("✅ Surface nominal")

        c1, c2 = st.columns(2)
        c1.metric("Confidence", f"{result['max_confidence']:.1%}")
        c2.metric("Detections", len(result["detections"]))
        st.markdown(f"_{result['summary']}_")

        if result["detections"]:
            df = pd.DataFrame(result["detections"])[["defect_type", "confidence", "severity", "area_pct"]]
            df.columns = ["Type", "Conf", "Severity", "Area %"]
            st.dataframe(df, hide_index=True, use_container_width=True)


def tab_forecasting(config):
    st.markdown("### 📈 Remaining Useful Life Forecasting")
    st.caption("Meta Prophet · NASA CMAPSS Turbofan + Milling datasets")

    fc = get_forecaster(config)

    col1, col2 = st.columns([1, 2])
    with col1:
        dataset = st.selectbox("Dataset", ["Turbofan (NASA CMAPSS)", "Milling (NASA)"])
        horizon = st.slider("Forecast horizon (days)", 7, 90, config["forecasting"]["forecast_horizon"])
        train_btn = st.button("Train & Forecast", type="primary", use_container_width=True)

    if train_btn:
        with st.spinner("Training Prophet..." if not fc.ready else "Forecasting..."):
            if not fc.ready:
                if "Milling" in dataset:
                    fc.train_milling()
                else:
                    fc.train_turbofan()
            result = fc.forecast_dict(horizon)
            st.session_state["forecast"] = result

    if not fc.ready and not train_btn:
        with col2:
            st.info("Click 'Train & Forecast' to train Prophet on the NASA dataset in your `data/turbofan/` folder.")
        return

    if fc.ready and "forecast" not in st.session_state:
        st.session_state["forecast"] = fc.forecast_dict(horizon)

    if "forecast" in st.session_state:
        result = st.session_state["forecast"]
        with col2:
            c1, c2, c3 = st.columns(3)
            c1.metric("Est. RUL", f"{result['current_rul']} cycles")
            c2.metric("Risk", result["failure_risk"].upper())
            c3.metric("Risk Score", f"{result['risk_score']:.2f}")
            st.caption(result["summary"])

        df = pd.DataFrame(result["table"])
        if "ds" in df.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["ds"], y=df["yhat"], name="Forecast", line=dict(color="#00c8f0", width=2)))
            fig.add_trace(go.Scatter(
                x=list(df["ds"]) + list(df["ds"][::-1]),
                y=list(df["yhat_upper"]) + list(df["yhat_lower"][::-1]),
                fill="toself", fillcolor="rgba(0,200,240,0.08)",
                line=dict(color="rgba(0,0,0,0)"), name="95% CI"
            ))
            fig.update_layout(title="RUL Forecast", xaxis_title="Date", yaxis_title="Remaining Useful Life", **PLOTLY_BASE)
            st.plotly_chart(fig, use_container_width=True)


def tab_knowledge(config):
    st.markdown("### 📚 Industrial Knowledge Base")
    st.caption("FAISS semantic search · all-MiniLM-L6-v2 embeddings")

    kb = get_kb(config)

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Query", placeholder="e.g. maintenance procedure for surface cracks")
    with col2:
        k = st.number_input("Top-K", 1, 10, config["knowledge"]["top_k"])

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Search", type="primary") and query:
            with st.spinner("Retrieving..."):
                result = kb.retrieve_dict(query, k)
                st.session_state["knowledge"] = result

    with c2:
        if st.button("Rebuild Index"):
            with st.spinner("Building FAISS index from data/knowledge_docs/..."):
                kb.build()
            st.success("Index rebuilt")

    if "knowledge" in st.session_state:
        result = st.session_state["knowledge"]
        st.caption(result["summary"])
        for i, chunk in enumerate(result["chunks"]):
            with st.expander(f"[{i+1}] {chunk['source']} — p.{chunk['page']}  (score: {chunk['score']:.3f})"):
                st.markdown(chunk["content"])

    st.divider()
    st.caption(f"Drop PDFs, TXTs, or DOCXs into `{config['paths']['knowledge_docs']}/` and rebuild the index.")
    st.caption("Your `maintenance_manual.txt` should live there.")


def tab_reasoning(config):
    st.markdown("### 🧠 Neuro-Symbolic Reasoning Engine")
    st.caption("Symbolic rules (deterministic) + Llama3 via Ollama (explanation layer)")

    vision = st.session_state.get("vision", {})
    forecast = st.session_state.get("forecast", {})
    knowledge = st.session_state.get("knowledge", {})

    if not vision:
        st.info("Run the **Perception** tab first — or enable demo mode below.")
        if st.checkbox("Use demo data"):
            vision = {
                "defect_found": True, "dominant_defect": "scratches",
                "max_confidence": 0.83, "summary": "Scratches detected at high confidence.",
                "detections": [{"defect_type": "scratches", "confidence": 0.83, "severity": "high", "area_pct": 8.4}]
            }
            forecast = {
                "current_rul": 22.0, "failure_risk": "high", "risk_score": 0.78,
                "trend": "degrading", "summary": "RUL=22. High risk. Degrading.",
                "table": []
            }
            knowledge = {
                "query": "scratch maintenance",
                "chunks": [{"source": "maintenance_manual.txt", "page": 1, "score": 0.88,
                            "content": "Surface scratches exceeding 0.3mm depth require immediate halt per ISO 9001-8.5."}],
                "summary": "1 chunk retrieved."
            }
        else:
            return

    if st.button("▶  Run SENTINEL Reasoning", type="primary", use_container_width=True):
        with st.spinner("Reasoning..."):
            reasoner = get_reasoner(config)
            kb = get_kb(config)
            if not knowledge:
                q = f"{vision.get('dominant_defect', 'defect')} maintenance procedure"
                knowledge = kb.retrieve_dict(q)
                st.session_state["knowledge"] = knowledge

            result = reasoner.decide_dict(vision, forecast, knowledge)
            st.session_state["decision"] = result

    if "decision" not in st.session_state:
        return

    result = st.session_state["decision"]
    sev = result["severity"]
    sev_color = {"critical": "#ff3333", "warning": "#ffaa00", "info": "#00cc66"}.get(sev, "#00c8f0")
    icon = {"critical": "🚨", "warning": "⚠", "info": "✅"}.get(sev, "ℹ")

    st.markdown(
        f'<div class="banner-{sev}">'
        f'<div class="sev-{sev}">{icon} {result["action"].replace("_", " ")}</div>'
        f'<div style="color:#6a8aaa;font-size:0.85rem;margin-top:4px">'
        f'Confidence: {result["confidence"]:.1%} &nbsp;·&nbsp; Rule: <code>{result["rule"]}</code> &nbsp;·&nbsp; Severity: {sev.upper()}'
        f'</div></div>',
        unsafe_allow_html=True
    )
    st.markdown("")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Reasoning Trace**")
        for step in result["trace"]:
            st.markdown(f'<div class="step">{step}</div>', unsafe_allow_html=True)

        st.markdown("")
        st.markdown("**Evidence**")
        for ev in result["evidence"]:
            st.markdown(f'<span class="pill">{ev}</span>', unsafe_allow_html=True)

        st.markdown("")
        st.info(f"**Recommended Action:** {result['recommendation']}")

    with col2:
        st.markdown("**LLM Explanation (Llama3)**")
        st.markdown(
            f'<div class="card" style="min-height:200px;font-size:0.84rem;color:#a0bcd0;white-space:pre-wrap;overflow-y:auto;max-height:380px">'
            f'{result["llm_explanation"]}</div>',
            unsafe_allow_html=True
        )


def tab_audit():
    st.markdown("### 📁 Decision Audit Log")
    st.caption("Every decision is traceable. Export as JSON for compliance records.")

    if "decision" not in st.session_state:
        st.info("No decision recorded yet — run the Reasoning tab first.")
        return

    record = {
        "timestamp": datetime.now().isoformat(),
        "system": "SENTINEL v1.0",
        "operator": "Kaustubh Ghale",
        **{k: v for k, v in st.session_state["decision"].items()},
        "vision_input": st.session_state.get("vision", {}),
        "forecast_input": {k: v for k, v in st.session_state.get("forecast", {}).items() if k != "table"},
    }

    st.json(record)
    st.download_button(
        "⬇  Export Audit Record",
        data=json.dumps(record, indent=2, default=str),
        file_name=f"sentinel_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
    )


def main():
    config = boot()
    sidebar(config)

    st.markdown('<div class="hdr">🛡 SENTINEL</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">OFFLINE NEURO-SYMBOLIC DECISION INTELLIGENCE &nbsp;·&nbsp; MUJ DS4270 &nbsp;·&nbsp; 2025–26</div>', unsafe_allow_html=True)

    tabs = st.tabs(["OVERVIEW", "PERCEPTION", "FORECASTING", "KNOWLEDGE", "REASONING", "AUDIT"])
    with tabs[0]: tab_overview()
    with tabs[1]: tab_perception(config)
    with tabs[2]: tab_forecasting(config)
    with tabs[3]: tab_knowledge(config)
    with tabs[4]: tab_reasoning(config)
    with tabs[5]: tab_audit()


if __name__ == "__main__":
    main()
