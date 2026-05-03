"""
app.py — Streamlit frontend for the multimodal Medical Imaging Fact-Checking RAG system.

Run with:
    streamlit run app.py

Requirements:
- The ChromaDB index must exist at output/chroma_db/
- Run first: python build_index.py --reset
"""

from collections import Counter

import streamlit as st
from rag_pipeline import FactCheckPipeline


# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedCheck — Medical Imaging Fact Checker",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }

.medcheck-header { display: flex; align-items: baseline; gap: 16px; margin-bottom: 0.25rem; }
.medcheck-title { font-family: 'DM Serif Display', serif; font-size: 2.6rem; font-weight: 400; color: #0f172a; letter-spacing: -0.02em; line-height: 1; }
.medcheck-subtitle { font-size: 0.85rem; font-weight: 400; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase; }
.medcheck-divider { width: 100%; height: 1px; background: linear-gradient(90deg, #0f172a 0%, #e2e8f0 60%); margin: 1rem 0 2rem; }
.header-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 1.25rem; }
.medical-warning { background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; border-radius: 10px; padding: 0.75rem 1rem; font-size: 0.82rem; line-height: 1.45; max-width: 420px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
.team-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.8rem 0.9rem; margin-bottom: 1.2rem; }
.team-name { font-size: 0.78rem; color: #334155; line-height: 1.7; }

.verdict-card { border-radius: 12px; padding: 1.5rem 2rem; margin: 1.5rem 0; border-left: 5px solid; animation: fadeSlideIn 0.4s ease-out; }
.verdict-true { background: #f0fdf4; border-color: #16a34a; }
.verdict-false { background: #fff1f2; border-color: #e11d48; }
.verdict-nei { background: #fffbeb; border-color: #d97706; }
.verdict-error { background: #f8fafc; border-color: #94a3b8; }

.verdict-label { font-family: 'DM Mono', monospace; font-size: 0.75rem; font-weight: 500; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.4rem; }
.verdict-true .verdict-label { color: #15803d; }
.verdict-false .verdict-label { color: #be123c; }
.verdict-nei .verdict-label { color: #b45309; }

.verdict-main { font-family: 'DM Serif Display', serif; font-size: 2rem; font-weight: 400; line-height: 1.1; margin-bottom: 0.75rem; }
.verdict-true .verdict-main { color: #14532d; }
.verdict-false .verdict-main { color: #881337; }
.verdict-nei .verdict-main { color: #78350f; }

.verdict-explanation { font-size: 0.95rem; color: #374151; line-height: 1.7; }

.evidence-item { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 0.75rem; font-size: 0.875rem; line-height: 1.6; color: #374151; position: relative; }
.evidence-score { position: absolute; top: 0.75rem; right: 1rem; font-family: 'DM Mono', monospace; font-size: 0.7rem; padding: 2px 8px; border-radius: 20px; font-weight: 500; }
.score-high { background: #dcfce7; color: #166534; }
.score-mid { background: #fef9c3; color: #854d0e; }
.score-low { background: #fee2e2; color: #9f1239; }

.evidence-source { font-family: 'DM Mono', monospace; font-size: 0.7rem; color: #94a3b8; margin-top: 0.5rem; }
.evidence-source a { color: #3b82f6; text-decoration: none; }
.evidence-source a:hover { text-decoration: underline; }

.section-header { font-family: 'DM Mono', monospace; font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase; color: #94a3b8; margin: 1.5rem 0 0.75rem; display: flex; align-items: center; gap: 8px; }
.section-header::after { content: ''; flex: 1; height: 1px; background: #e2e8f0; }

.reasoning-block { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem 1.25rem; font-size: 0.875rem; line-height: 1.7; color: #475569; }

.stats-pill { display: inline-block; font-family: 'DM Mono', monospace; font-size: 0.72rem; background: #f1f5f9; color: #475569; padding: 3px 10px; border-radius: 20px; margin-right: 6px; margin-bottom: 6px; }
.confidence-pill { display: inline-block; font-family: 'DM Mono', monospace; font-size: 0.72rem; background: #ecfeff; color: #155e75; padding: 3px 10px; border-radius: 20px; margin-right: 6px; margin-bottom: 6px; }

.modality-pill { display: inline-block; font-family: 'DM Mono', monospace; font-size: 0.7rem; background: #eef2ff; color: #3730a3; padding: 3px 9px; border-radius: 20px; margin-right: 5px; margin-bottom: 5px; }

.nei-note { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 8px; padding: 0.85rem 1rem; font-size: 0.85rem; line-height: 1.6; margin-bottom: 1rem; }

.history-item { border-bottom: 1px solid #f1f5f9; padding: 0.6rem 0; font-size: 0.85rem; display: flex; align-items: center; gap: 10px; }
.hist-badge { font-size: 0.65rem; font-family: 'DM Mono', monospace; padding: 2px 7px; border-radius: 4px; white-space: nowrap; flex-shrink: 0; }
.hist-true { background: #dcfce7; color: #166534; }
.hist-false { background: #fee2e2; color: #9f1239; }
.hist-nei { background: #fef9c3; color: #854d0e; }
.hist-err { background: #f1f5f9; color: #64748b; }

.sidebar-label { font-family: 'DM Mono', monospace; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.1em; color: #94a3b8; margin-bottom: 0.3rem; }

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)


# ── Pipeline init ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline(top_k, min_score, retrieval_strategy, multilingual):
    return FactCheckPipeline(
        verbose=False,
        top_k=top_k,
        min_score=min_score,
        retrieval_strategy=retrieval_strategy,
        multilingual=multilingual,
    )


# ── Helpers ───────────────────────────────────────────────────────────
def pretty_modality(modality: str) -> str:
    mapping = {
        "ct": "CT",
        "mri": "MRI",
        "ultrasound": "Ultrasound",
        "xray": "X-ray",
        "nuclear": "Nuclear",
        "general": "General",
    }
    return mapping.get(modality, modality)


def detected_modalities_from_result(result) -> list[str]:
    if not result or not result.retrieved:
        return []

    modalities = []
    for chunk in result.retrieved:
        m = chunk.get("modality", "")
        if m and m not in modalities:
            modalities.append(m)

    return modalities


# ── Session state ─────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "claim_input" not in st.session_state:
    st.session_state["claim_input"] = ""

if "last_claim" not in st.session_state:
    st.session_state.last_claim = ""


# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='font-family:"DM Serif Display",serif;font-size:1.4rem;color:#0f172a;margin-bottom:0.25rem'>
        MedCheck
    </div>
    <div style='font-size:0.72rem;color:#94a3b8;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:1.5rem'>
        Medical Imaging · Fact Checker
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="team-card">
        <div class="sidebar-label" style="margin-bottom:0.35rem">Team</div>
        <div class="team-name">Irene Alférez Gómez</div>
        <div class="team-name">Mónica Higueras García</div>
        <div class="team-name">Elena Navarro Alfaro</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label">Retrieval settings</div>', unsafe_allow_html=True)
    top_k = st.slider("Chunks to retrieve (K)", min_value=1, max_value=10, value=5, step=1)
    min_score = st.slider("Min similarity score", min_value=0.0, max_value=1.0, value=0.25, step=0.05)


    # Fixed best-performing retrieval configuration.
    # The user cannot change this in the demo to avoid accidental evaluation/demo drift.
    strategy_label = "Hybrid + Rerank"
    retrieval_strategy = "hybrid_rerank"

    # Fixed multilingual support for the final demo.
    multilingual = True

    st.markdown('<div class="sidebar-label" style="margin-top:1rem">Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.8rem;color:#475569;line-height:1.6'>
        <span style='font-family:"DM Mono",monospace;font-size:0.72rem;background:#f1f5f9;padding:2px 7px;border-radius:4px'>qwen3:8b</span><br>
        <span style='font-size:0.72rem;color:#94a3b8'>UC3M Ollama · think=False · T=0.0</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label" style="margin-top:1.5rem">Corpus</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.78rem;color:#475569;line-height:1.8'>
        MedlinePlus · PubMed<br>
        <span style='color:#94a3b8;font-size:0.72rem'>
            CT · MRI · Ultrasound · X-ray · Nuclear Medicine
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label" style="margin-top:1.5rem">Verdicts</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.76rem;color:#64748b;line-height:1.8'>
        <b>TRUE</b>: supported by retrieved evidence<br>
        <b>FALSE</b>: contradicted by retrieved evidence<br>
        <b>NEI</b>: insufficient evidence in corpus
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown(
            '<div class="sidebar-label" style="margin-top:1.5rem">Recent claims</div>',
            unsafe_allow_html=True,
        )

        for item in reversed(st.session_state.history[-8:]):
            v = item["verdict"]
            cls = {
                "TRUE": "hist-true",
                "FALSE": "hist-false",
                "NOT ENOUGH INFORMATION": "hist-nei",
            }.get(v, "hist-err")

            short = {
                "TRUE": "TRUE",
                "FALSE": "FALSE",
                "NOT ENOUGH INFORMATION": "NEI",
            }.get(v, "ERR")

            claim_short = item["claim"][:38] + ("…" if len(item["claim"]) > 38 else "")

            st.markdown(f"""
            <div class="history-item">
                <span class="hist-badge {cls}">{short}</span>
                <span style="color:#475569;font-size:0.78rem">{claim_short}</span>
            </div>
            """, unsafe_allow_html=True)

        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()


# ── Main header ───────────────────────────────────────────────────────
st.markdown("""
<div class="header-row">
    <div>
        <div class="medcheck-header">
            <div class="medcheck-title">MedCheck</div>
            <div class="medcheck-subtitle">Multimodal Medical Imaging Fact Verification</div>
        </div>
    </div>
    <div class="medical-warning">
        ⚠️ <b>AI-based support tool.</b> For medical decisions, always consult a healthcare professional.
    </div>
</div>
<div class="medcheck-divider"></div>
""", unsafe_allow_html=True)


# ── Load pipeline ─────────────────────────────────────────────────────
try:
    pipeline = load_pipeline(top_k, min_score, retrieval_strategy, multilingual)

    st.markdown(f"""
    <div style='margin-bottom:1.5rem'>
        <span class="stats-pill">● System ready</span>
        <span class="stats-pill">Hybrid + Rerank</span>
        <span class="stats-pill">MedlinePlus + PubMed</span>
        <span class="stats-pill">ChromaDB · cosine</span>
        <span class="stats-pill">all-MiniLM-L6-v2</span>
        <span class="stats-pill">CT · MRI · US · X-ray · Nuclear</span>
    </div>
    """, unsafe_allow_html=True)

except Exception as e:
    st.error(f"Could not load pipeline: {e}")
    st.info("Make sure ChromaDB index exists at output/chroma_db/ — run: `python build_index.py --reset`")
    st.stop()


# ── Example claims ────────────────────────────────────────────────────
examples = [
    "CT scans use ionizing radiation",
    "MRI does not use ionizing radiation",
    "La resonancia magnética no utiliza radiación ionizante",
    "La ecografía utiliza ondas sonoras para crear imágenes",
    "PET scans use radioactive tracers",
    "Las radiografías usan campos magnéticos",
]

cols = st.columns(len(examples))

for i, ex in enumerate(examples):
    with cols[i]:
        if st.button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state["claim_input"] = ex
            st.session_state.last_result = None
            st.session_state.last_claim = ""
            st.rerun()


# ── Claim input form ──────────────────────────────────────────────────
with st.form(key="claim_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1])

    with col_input:
        claim = st.text_input(
            label="claim_input",
            label_visibility="collapsed",
            placeholder="Enter a medical imaging claim in English or Spanish…",
            key="claim_input",
        )

    with col_btn:
        verify_btn = st.form_submit_button("Verify →", type="primary", use_container_width=True)


# ── Verification logic ────────────────────────────────────────────────
if verify_btn:
    current_claim = st.session_state.claim_input.strip()

    if not current_claim:
        st.warning("Please enter a claim to verify.")
        st.session_state.last_result = None
        st.session_state.last_claim = ""
    else:
        with st.spinner("Retrieving evidence and verifying the claim…"):
            try:
                result = pipeline.verify(current_claim)

                st.session_state.last_result = result
                st.session_state.last_claim = current_claim

                st.session_state.history.append({
                    "claim": current_claim,
                    "verdict": result.verdict,
                })

            except Exception as e:
                st.error(f"Verification failed: {e}")
                st.stop()


# ── Results display ───────────────────────────────────────────────────
result = st.session_state.last_result

# If the user edits the input after a verification, hide the previous result
# instead of showing an outdated verdict for a new claim.
if result and st.session_state.get("last_claim", "") != st.session_state.get("claim_input", "").strip():
    result = None

if result:
    v = result.verdict

    card_class = {
        "TRUE": "verdict-true",
        "FALSE": "verdict-false",
        "NOT ENOUGH INFORMATION": "verdict-nei",
    }.get(v, "verdict-error")

    icon = {
        "TRUE": "✓",
        "FALSE": "✗",
        "NOT ENOUGH INFORMATION": "?",
    }.get(v, "!")

    label = {
        "TRUE": "Verified — true",
        "FALSE": "Verified — false",
        "NOT ENOUGH INFORMATION": "Insufficient evidence",
        "PARSE_ERROR": "Parse error",
    }.get(v, v)

    st.markdown(f"""
    <div class="verdict-card {card_class}">
        <div class="verdict-label">{label}</div>
        <div class="verdict-main">{icon} {v}</div>
        <div class="verdict-explanation">{result.explanation}</div>
    </div>
    """, unsafe_allow_html=True)

    if v == "NOT ENOUGH INFORMATION":
        st.markdown("""
        <div class="nei-note">
            <b>Note:</b> NOT ENOUGH INFORMATION means the system did not find sufficient evidence
            in the current corpus to verify the claim. It does not necessarily mean the claim is false.
        </div>
        """, unsafe_allow_html=True)

    latency = f"{result.latency_s:.1f}s"
    confidence_score = getattr(result, "confidence_score", 0.0)

    st.markdown(f"""
    <div style="margin-bottom:1rem">
        <span class="stats-pill">⏱ {latency}</span>
        <span class="confidence-pill">confidence {confidence_score:.3f}</span>
    </div>
    """, unsafe_allow_html=True)

    retrieved_modalities = detected_modalities_from_result(result)

    if retrieved_modalities:
        st.markdown('<div class="section-header">Retrieved modalities</div>', unsafe_allow_html=True)

        modality_counts = Counter(chunk.get("modality", "unknown") for chunk in result.retrieved)
        modality_html = ""

        for modality, count in modality_counts.items():
            modality_html += (
                f'<span class="modality-pill">{pretty_modality(modality)} · {count}</span>'
            )

        st.markdown(f"<div style='margin-bottom:1rem'>{modality_html}</div>", unsafe_allow_html=True)

    col_ev, col_reas = st.columns([3, 2])

    with col_ev:
        st.markdown('<div class="section-header">Retrieved evidence</div>', unsafe_allow_html=True)

        if result.retrieved:
            for i, chunk in enumerate(result.retrieved):
                score = result.retrieval_scores[i] if i < len(result.retrieval_scores) else 0

                score_cls = (
                    "score-high"
                    if score >= 0.65
                    else ("score-mid" if score >= 0.45 else "score-low")
                )

                source = chunk.get("source", "")
                title = chunk.get("title", "")[:55]
                section = chunk.get("section", "")[:40]
                url = chunk.get("url", "")
                modality = pretty_modality(chunk.get("modality", ""))
                text = chunk.get("text", "")[:400]

                if len(chunk.get("text", "")) > 400:
                    text += "…"

                src_label = "MedlinePlus" if source == "medlineplus" else "PubMed"

                link_html = f'<a href="{url}" target="_blank">{src_label} · {title}</a>'

                if section:
                    link_html += f' · <em>{section}</em>'

                if modality:
                    link_html += f' · {modality}'

                st.markdown(f"""
                <div class="evidence-item">
                    <span class="evidence-score {score_cls}">{score:.3f}</span>
                    {text}
                    <div class="evidence-source">{link_html}</div>
                </div>
                """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="evidence-item" style="color:#94a3b8;font-style:italic">
                No evidence retrieved above the minimum score threshold.
            </div>
            """, unsafe_allow_html=True)

    with col_reas:
        if getattr(result, "summary", ""):
            st.markdown('<div class="section-header">Data summary</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="reasoning-block">{result.summary}</div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">Reasoning summary</div>', unsafe_allow_html=True)

        if result.reasoning:
            st.markdown(f"""
            <div class="reasoning-block">{result.reasoning}</div>
            """, unsafe_allow_html=True)

        if result.sources:
            st.markdown('<div class="section-header">Sources</div>', unsafe_allow_html=True)

            for src in result.sources:
                st.markdown(f"""
                <div style="font-size:0.78rem;color:#64748b;font-family:'DM Mono',monospace;
                            padding:4px 0;border-bottom:1px solid #f1f5f9">
                    {src}
                </div>
                """, unsafe_allow_html=True)

        if result.evidence:
            st.markdown('<div class="section-header">Key evidence</div>', unsafe_allow_html=True)

            for ev in result.evidence[:4]:
                st.markdown(f"""
                <div style="font-size:0.82rem;color:#374151;padding:6px 10px;
                            border-left:3px solid #e2e8f0;margin-bottom:6px;line-height:1.6">
                    {ev}
                </div>
                """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#94a3b8">
        <div style="font-family:'DM Serif Display',serif;font-size:1.4rem;color:#cbd5e1;margin-bottom:0.75rem">
            Enter a claim above to begin
        </div>
        <div style="font-size:0.85rem;line-height:1.8;max-width:560px;margin:0 auto">
            This system verifies medical claims about CT, MRI, ultrasound, X-ray and nuclear medicine
            using evidence retrieved from MedlinePlus and PubMed.
        </div>
    </div>
    """, unsafe_allow_html=True)