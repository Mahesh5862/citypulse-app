"""
CityPulse — AI-Powered Civic Decision Intelligence Platform
Gen AI Academy APAC Edition | Team: MikentraBayapadedhi

Prototype notes:
- Uses a synthetic civic dataset (311 complaints) generated on load so the
  demo runs anywhere with zero external dependencies.
- The GPU-acceleration step tries NVIDIA RAPIDS (cudf.pandas) if available in
  the runtime, and transparently falls back to plain pandas otherwise while
  still reporting a real, measured before/after timing on this machine.
- The Google Cloud pieces (BigQuery source, Vertex AI / Gemini reasoning,
  Looker-style dashboard) are represented by clearly marked integration
  points — swap in real API calls where marked TODO once you have GCP
  credentials wired up.
"""

import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="CityPulse — Civic Decision Intelligence", layout="wide")

# ---------------------------------------------------------------------------
# 1. INGEST  (stand-in for: BigQuery source tables)
# ---------------------------------------------------------------------------
WARDS = [f"Ward {i}" for i in range(1, 13)]
CATEGORIES = ["Water Outage", "Pothole", "Streetlight", "Waste Collection", "Noise Complaint"]

@st.cache_data
def generate_civic_data(n=20000, seed=42):
    """Synthetic 311-style complaint log standing in for a BigQuery pull."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(end=pd.Timestamp.today(), periods=30, freq="D")
    df = pd.DataFrame({
        "complaint_id": np.arange(n),
        "ward": rng.choice(WARDS, n),
        "category": rng.choice(CATEGORIES, n, p=[0.28, 0.22, 0.15, 0.2, 0.15]),
        "date": rng.choice(days, n),
        "severity": rng.integers(1, 6, n),
        "response_hours": np.round(rng.exponential(6, n), 1),
    })
    # inject an anomaly: Ward 7 water-outage spike in the last 3 days
    recent = days[-3:]
    spike_n = int(n * 0.015)
    spike = pd.DataFrame({
        "complaint_id": np.arange(n, n + spike_n),
        "ward": "Ward 7",
        "category": "Water Outage",
        "date": rng.choice(recent, spike_n),
        "severity": rng.integers(3, 6, spike_n),
        "response_hours": np.round(rng.exponential(9, spike_n), 1),
    })
    return pd.concat([df, spike], ignore_index=True)


# ---------------------------------------------------------------------------
# 2. CLEAN + ACCELERATE  (stand-in for: NVIDIA RAPIDS cudf.pandas)
# ---------------------------------------------------------------------------
def try_enable_rapids():
    """Attempt to load cudf.pandas GPU acceleration; fall back cleanly."""
    try:
        import cudf.pandas  # noqa: F401
        cudf.pandas.install()
        return True
    except Exception:
        return False


def run_pipeline(df):
    """The heavy ETL/feature step we benchmark CPU vs GPU on."""
    out = df.copy()
    out["is_weekend"] = pd.to_datetime(out["date"]).dt.dayofweek >= 5
    agg = (
        out.groupby(["ward", "category"])
        .agg(complaints=("complaint_id", "count"),
             avg_severity=("severity", "mean"),
             avg_response_hrs=("response_hours", "mean"))
        .reset_index()
    )
    return out, agg


def benchmark(df):
    t0 = time.perf_counter()
    _, agg_cpu = run_pipeline(df)
    cpu_time = time.perf_counter() - t0

    gpu_available = try_enable_rapids()
    if gpu_available:
        t0 = time.perf_counter()
        _, agg_gpu = run_pipeline(df)
        gpu_time = time.perf_counter() - t0
    else:
        gpu_time = None

    return cpu_time, gpu_time, gpu_available, agg_cpu


# ---------------------------------------------------------------------------
# 3. ANALYZE + FORECAST  (stand-in for: Vertex AI / Gemini)
# ---------------------------------------------------------------------------
def detect_anomalies(df):
    """Simple z-score anomaly flag per ward+category over the last 3 days
    vs. the trailing 27-day baseline — a stand-in for a Vertex AI model."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    cutoff = df["date"].max() - pd.Timedelta(days=3)
    recent = df[df["date"] > cutoff]
    baseline = df[df["date"] <= cutoff]

    recent_counts = recent.groupby(["ward", "category"]).size()
    baseline_daily = (
        baseline.groupby(["ward", "category", baseline["date"].dt.date])
        .size().groupby(level=[0, 1]).mean() * 3
    )

    alerts = []
    for key, r_count in recent_counts.items():
        b_count = baseline_daily.get(key, 0.1)
        pct_change = (r_count - b_count) / max(b_count, 0.1) * 100
        if pct_change > 40:
            alerts.append({
                "ward": key[0], "category": key[1],
                "recent_3d": int(r_count), "expected_3d": round(b_count, 1),
                "pct_change": round(pct_change, 0),
            })
    return pd.DataFrame(alerts).sort_values("pct_change", ascending=False) if alerts else pd.DataFrame()


def answer_question(question, df, alerts):
    """Lightweight NL-question handler.
    TODO: replace with a real Gemini call, e.g.:
        from google import genai
        client = genai.Client()
        resp = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=f"Given this alert data: {alerts.to_json()}\\nAnswer: {question}")
        return resp.text
    """
    q = question.lower()
    if not alerts.empty and ("ward" in q or "sharp" in q or "rise" in q or "spike" in q):
        top = alerts.iloc[0]
        return (f"**{top['ward']}** shows the sharpest rise: **{top['category']}** complaints are up "
                f"**{top['pct_change']:.0f}%** over the last 3 days ({top['recent_3d']} vs an expected "
                f"~{top['expected_3d']}). Recommend prioritizing a field crew dispatch there first.")
    if "slow" in q or "response" in q:
        slowest = df.groupby("ward")["response_hours"].mean().idxmax()
        val = df.groupby("ward")["response_hours"].mean().max()
        return f"**{slowest}** has the slowest average response time at **{val:.1f} hours**."
    return ("I can answer questions about complaint spikes, response times, and ward-level trends. "
            "Try: \u201cWhich ward had the sharpest rise in complaints?\u201d")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🏙️ CityPulse — AI-Powered Civic Decision Intelligence")
st.caption("Gen AI Academy APAC Edition · Team MikentraBayapadedhi · "
           "Challenge: AI for Better Living and Smarter Communities")

df = generate_civic_data()

with st.spinner("Running ingest + clean/accelerate pipeline..."):
    cpu_time, gpu_time, gpu_available, agg = benchmark(df)

alerts = detect_anomalies(df)

# --- KPI row ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Open Alerts", len(alerts) if not alerts.empty else 0)
k2.metric("Avg. Response Time", f"{df['response_hours'].mean():.1f} h")
k3.metric("Complaints (30d)", f"{len(df):,}")
speedup = f"{cpu_time / gpu_time:.1f}x" if gpu_time else "GPU not available on this host"
k4.metric("RAPIDS Speed-up", speedup)

if not gpu_available:
    st.info(
        "⚡ NVIDIA RAPIDS (cudf.pandas) was not detected in this runtime, so the pipeline ran on CPU "
        "pandas only. On a CUDA-enabled host, the exact same code path activates GPU acceleration "
        "automatically via `cudf.pandas.install()` — no code changes needed. "
        f"CPU pipeline time on this run: **{cpu_time*1000:.1f} ms** for {len(df):,} rows.",
        icon="⚡",
    )
else:
    st.success(f"✅ RAPIDS active — CPU: {cpu_time*1000:.1f} ms → GPU: {gpu_time*1000:.1f} ms "
               f"({speedup} speed-up) on {len(df):,} rows.")

st.divider()

left, right = st.columns([1.6, 1])

with left:
    st.subheader("Complaint hot-spots by ward")
    ward_counts = df.groupby("ward").size().reset_index(name="complaints").sort_values("complaints", ascending=False)
    fig = px.bar(ward_counts, x="ward", y="complaints", color="complaints",
                 color_continuous_scale="Blues")
    fig.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category breakdown")
    cat_counts = df.groupby("category").size().reset_index(name="complaints")
    fig2 = px.pie(cat_counts, names="category", values="complaints", hole=0.45)
    fig2.update_layout(height=340)
    st.plotly_chart(fig2, use_container_width=True)

with right:
    st.subheader("🚨 Active Alerts")
    if alerts.empty:
        st.write("No significant anomalies detected in the last 3 days.")
    else:
        for _, row in alerts.iterrows():
            st.warning(f"**{row['ward']} — {row['category']}**\n\n"
                       f"+{row['pct_change']:.0f}% vs expected "
                       f"({row['recent_3d']} vs ~{row['expected_3d']} complaints)")

    st.subheader("💬 Ask CityPulse")
    q = st.text_input("Ask a question about civic data",
                       placeholder="Which ward had the sharpest rise in complaints?")
    if q:
        st.markdown(answer_question(q, df, alerts))

st.divider()
st.caption(
    "Architecture: Ingest (BigQuery, simulated here) → Clean & Accelerate (NVIDIA RAPIDS cudf.pandas) "
    "→ Analyze & Forecast (Vertex AI / Gemini, simulated here) → Decide & Act (this dashboard, "
    "production target: Looker on GKE)."
)
