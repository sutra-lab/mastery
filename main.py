"""Mastery — pick a topic, immerse, internalize.

Run:
    streamlit run main.py
"""
import streamlit as st

st.set_page_config(
    page_title="Mastery",
    page_icon="🎓",
    layout="wide",
)


# ── Topic registry ───────────────────────────────────────────
# Add a new entry here to expose a new learning area.
# Each tool's `page` is a path relative to this main.py.

TOPICS = {
    "options": {
        "label": "📊 Options Theory",
        "summary": "Strategies, Greeks, payoff diagrams, Black-Scholes intuition",
        "ready": True,
        "tools": [
            {
                "title": "🎯 Strategy Drill",
                "desc": "Random market scenarios → pick the right structure → see why right answers fit and why others don't.",
                "page": "pages/01_drill.py",
            },
            {
                "title": "🧪 Black-Scholes Playground",
                "desc": "Interactive pricer: drag sliders for spot/strike/IV/days, watch Greeks + P&L curves respond live.",
                "page": "pages/02_pricer.py",
            },
        ],
    },
    "macro": {
        "label": "🌍 Macro & Markets",
        "summary": "Fed cycles, rates, yield curves, vol regimes, sector rotation",
        "ready": False,
        "tools": [],
    },
    "stats": {
        "label": "📐 Probability & Statistics for Trading",
        "summary": "Kelly criterion, Bayesian updating, expected value, distribution thinking",
        "ready": True,
        "tools": [
            {
                "title": "🎲 Kelly Criterion",
                "desc": "Find the optimal bet size, then simulate why over-betting destroys you. The most useful idea in position sizing.",
                "page": "pages/03_kelly.py",
            },
            {
                "title": "🎢 Variance Simulator",
                "desc": "Run thousands of trade sequences with positive edge. See how wide the outcome distribution actually is.",
                "page": "pages/04_variance.py",
            },
            {
                "title": "🧮 Bayesian Updater",
                "desc": "Start with a prior, layer in evidence, watch your belief update the right way. Pre-built trading scenarios.",
                "page": "pages/05_bayes.py",
            },
            {
                "title": "📏 Trade Sizer",
                "desc": "Kelly applied as a real position-sizing tool. Inputs bankroll + edge → outputs # contracts at full/half/quarter Kelly with confidence and correlation adjustments.",
                "page": "pages/06_sizer.py",
            },
        ],
    },
    "risk": {
        "label": "🛡 Risk Management",
        "summary": "Position sizing, drawdown discipline, portfolio Greeks, correlation traps",
        "ready": False,
        "tools": [],
    },
    "behavioral": {
        "label": "🧠 Behavioral Finance",
        "summary": "Cognitive biases, narrative traps, why edges decay, the trader's mindset",
        "ready": False,
        "tools": [],
    },
    "ml_trading": {
        "label": "🤖 ML for Trading",
        "summary": "Feature engineering, walk-forward validation, regime models, why most ML in finance fails",
        "ready": False,
        "tools": [],
    },
}


# ── Header ───────────────────────────────────────────────────

st.title("🎓 Mastery")
st.markdown("### Pick your poison.")
st.caption("Pick a topic and immerse. Add 10 minutes a day, internalize over weeks.")

st.divider()


# ── Topic selector ───────────────────────────────────────────

choice_keys = list(TOPICS.keys())
default_idx = 0  # Options first


def _label_for(k):
    t = TOPICS[k]
    return t["label"] + ("" if t["ready"] else "  (coming soon)")


choice = st.selectbox(
    "Topic",
    options=choice_keys,
    index=default_idx,
    format_func=_label_for,
    label_visibility="collapsed",
)

topic = TOPICS[choice]
st.markdown(f"#### {topic['label']}")
st.caption(topic["summary"])
st.markdown("")


# ── Tool grid for the chosen topic ───────────────────────────

if not topic["ready"]:
    st.info("This topic is queued for a future session. Tell me what you want here, and I'll build it next.")
elif not topic["tools"]:
    st.warning("Topic is marked ready but has no tools yet.")
else:
    cols = st.columns(len(topic["tools"]))
    for col, tool in zip(cols, topic["tools"]):
        with col:
            with st.container(border=True):
                st.markdown(f"### {tool['title']}")
                st.caption(tool["desc"])
                if st.button("Launch →", key=tool["page"], use_container_width=True, type="primary"):
                    st.switch_page(tool["page"])


# ── Footer / roadmap hint ────────────────────────────────────

st.divider()
ready_count = sum(1 for t in TOPICS.values() if t["ready"])
total_count = len(TOPICS)
st.caption(f"**{ready_count} of {total_count}** topics live. New topics added as you decide what's next.")

with st.expander("What's queued"):
    for k, t in TOPICS.items():
        status = "✅" if t["ready"] else "🔜"
        st.markdown(f"- {status} **{t['label']}** — {t['summary']}")
