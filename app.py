import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# PAGE CONFIGURATION & HEADER
# ---------------------------------------------------------
st.set_page_config(
    page_title="Sensor Capability Certifier — DMAIC-GML",
    page_icon="🏙️",
    layout="wide"
)

st.title("🏙️ Heterogeneous Sensor Process Capability (Cpk) Certifier")
st.caption("Real-Time Ingestion Governance & Batch Capability Certification for Crowdsourced Telemetry")

st.info(
    "🔬 **Methodological Context:**\n\n"
    "Lightweight computer vision models (e.g., MobileNetV2) deployed on crowdsourced mobile edge devices suffer from extreme "
    "**Hardware-Induced Batch Variance**. Disparate camera sensors, optical stabilization profiles, and vehicle motion blur introduce "
    "severe non-linear noise. This prototype implements **DMAIC-GML Batch Monitoring**: evaluating incoming telemetry confidence "
    "distributions against hard specification limits ($USL=1.00, LSL=0.70$) to enforce an automated **Zone C Ingestion Gate ($C_{pk} \\ge 1.00$)**."
)

# ---------------------------------------------------------
# SIDEBAR CONTROLS & SENSOR NOISE SIMULATOR
# ---------------------------------------------------------
st.sidebar.header("🕹️ Sensor Hardware & Governance Controls")

st.sidebar.markdown("### 1. Target Hardware & Sensor Profile")
sensor_profile = st.sidebar.selectbox(
    "Select Hardware Profile:",
    [
        "High-End CMOS Sensor (Optimal Optical Stabilization)",
        "Mid-Tier Mobile Camera (Moderate ISP Jitter & Vibration)",
        "Low-Cost CMOS Module (Severe Motion Blur & Rolling Shutter)"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Zone B Optimization Kernel")
kernel_preset = st.sidebar.radio(
    "Optimization Kernel State:",
    ["Cell 7: Robust Optimal State (Locked)", "Ungoverned High-Jitter State"]
)

if kernel_preset == "Cell 7: Robust Optimal State (Locked)":
    weight_decay = 1e-4
    pooling_type = "Global Average Pooling (GAP) - Locked"
    frame_skip = "Step-K Downsampling Enabled"
else:
    weight_decay = 1e-5
    pooling_type = "Standard Flatten Layer"
    frame_skip = "Raw Continuous Stream"

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Zone C Ingestion Thresholds")
lsl_threshold = st.sidebar.slider("Lower Specification Limit (LSL)", 0.60, 0.80, 0.70)
target_cpk = st.sidebar.slider("Minimum Required Cpk Target", 0.80, 1.67, 1.00)

# ---------------------------------------------------------
# STREAM SIMULATION ENGINE
# ---------------------------------------------------------
@st.cache_data
def simulate_sensor_stream(hardware, decay, pooling, skip):
    np.random.seed(303)
    batches = np.arange(1, 31)
    
    # Base confidence location
    base_acc = 0.9580 if hardware == "High-End CMOS Sensor (Optimal Optical Stabilization)" else 0.8650
    
    # Variance based on kernel and sensor
    if pooling == "Global Average Pooling (GAP) - Locked" and decay == 1e-4:
        noise_std = 0.0025
    else:
        noise_std = 0.0085
        
    if hardware == "Low-Cost CMOS Module (Severe Motion Blur & Rolling Shutter)":
        noise_std *= 1.75
        
    confidences = base_acc + np.random.normal(0, noise_std, 30)
    confidences = np.clip(confidences, 0.45, 0.998)
    
    mr_values = np.abs(np.diff(confidences))
    mr_values = np.insert(mr_values, 0, np.nan)
    
    df = pd.DataFrame({
        "Batch": batches,
        "Batch_Confidence_Mean": np.round(confidences, 6),
        "Moving_Range_mR": np.round(mr_values, 6)
    })
    return df

stream_df = simulate_sensor_stream(sensor_profile, weight_decay, pooling_type, frame_skip)

# Process Capabilities
valid_mr = stream_df["Moving_Range_mR"].dropna()
mean_confidence = stream_df["Batch_Confidence_Mean"].mean()
avg_mr = valid_mr.mean()

d2 = 1.128
d4 = 3.267
sigma_mr = avg_mr / d2
ucl_i = mean_confidence + 3 * sigma_mr
lcl_i = mean_confidence - 3 * sigma_mr
ucl_mr = d4 * avg_mr

# Process Capability Index (Cpk)
usl = 1.0000
cpk_upper = (usl - mean_confidence) / (3 * sigma_mr) if sigma_mr > 0 else 0
cpk_lower = (mean_confidence - lsl_threshold) / (3 * sigma_mr) if sigma_mr > 0 else 0
cpk = min(cpk_upper, cpk_lower)

# DPMO
defects = stream_df[stream_df["Batch_Confidence_Mean"] < lsl_threshold].shape[0]
dpmo = (defects / 30) * 1_000_000

# Gate Approval
ooc_mr_breaches = stream_df[stream_df["Moving_Range_mR"] > ucl_mr].shape[0]
gate_approved = (cpk >= target_cpk) and (ooc_mr_breaches == 0)

# ---------------------------------------------------------
# DASHBOARD TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📸 Telemetry Stream & Ingestion Gate",
    "📈 Zone C SPC Control Charts",
    "🧮 Cpk & Hardware Variance Math",
    "🏗️ Crowdsourced Telemetry Blueprint"
])

# ---------------------------------------------------------
# TAB 1: TELEMETRY STREAM & INGESTION GATE
# ---------------------------------------------------------
with tab1:
    st.markdown("### Active Crowdsourced Telemetry Feed")
    
    col_vis, col_status = st.columns([1, 1.2])
    
    with col_vis:
        st.markdown("#### Sensor Feed Preview")
        st.image(
            "MyProfessional_Pic.jpg",
            caption="Telemetry Frame (Road Surface / Infrastructure Sensor Stream)",
            use_container_width=True
        )
        
    with col_status:
        st.markdown("#### Cloud Ingestion Gate Status")
        
        if gate_approved:
            st.success(
                f"✅ **STREAM CERTIFIED & INGESTED ($C_{{pk}} = {cpk:.2f} \\ge {target_cpk:.2f}$)**\n\n"
                "Hardware variance is stochastically controlled. Telemetry stream authorized to write to municipal asset database."
            )
        else:
            st.error(
                f"❌ **INGESTION BLOCKED ($C_{{pk}} = {cpk:.2f} < {target_cpk:.2f}$)**\n\n"
                f"Detected Excessive Jitter ($DPMO = {dpmo:,.0f}$) or $UCL_{{mR}}$ breaches. Corrupted sensor stream rejected."
            )
            
        st.divider()
        
        m1, m2 = st.columns(2)
        m1.metric("Batch Process Capability (Cpk)", f"{cpk:.3f}", delta="Capable" if cpk >= target_cpk else "Incapable", delta_color="normal" if cpk >= target_cpk else "inverse")
        m2.metric("Calculated DPMO", f"{dpmo:,.0f}", help="Defects Per Million Opportunities")
        
        g1, g2 = st.columns(2)
        g1.metric("Mean Batch Confidence (X̄)", f"{mean_confidence:.4f}")
        g2.metric("Average Moving Range (mR)", f"{avg_mr:.6f}")

# ---------------------------------------------------------
# TAB 2: SPC CONTROL CHARTS
# ---------------------------------------------------------
with tab2:
    st.markdown("### Individuals & Moving Range (I-mR) Control Charts")
    st.caption("Monitoring 30 consecutive crowdsourced telemetry batches to isolate motion blur from true physical anomalies.")
    
    # Individuals Chart
    fig_i = go.Figure()
    fig_i.add_trace(go.Scatter(x=stream_df["Batch"], y=stream_df["Batch_Confidence_Mean"], mode='lines+markers', name='Batch Confidence Mean', line=dict(color='#1f77b4', width=2)))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[mean_confidence, mean_confidence], mode='lines', name=f'Mean (X̄ = {mean_confidence:.4f})', line=dict(color='green', dash='dash')))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[ucl_i, ucl_i], mode='lines', name=f'UCL ({ucl_i:.4f})', line=dict(color='red', dash='dot')))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[lcl_i, lcl_i], mode='lines', name=f'LCL ({lcl_i:.4f})', line=dict(color='red', dash='dot')))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[lsl_threshold, lsl_threshold], mode='lines', name=f'LSL Floor ({lsl_threshold:.2f})', line=dict(color='orange', dash='solid')))
    
    fig_i.update_layout(title="Individuals (I) Chart — Telemetry Batch Means", xaxis_title="Batch Sequence", yaxis_title="Mean Confidence", template="plotly_white")
    st.plotly_chart(fig_i, use_container_width=True)
    
    # Moving Range Chart
    fig_mr = go.Figure()
    fig_mr.add_trace(go.Scatter(x=stream_df["Batch"], y=stream_df["Moving_Range_mR"], mode='lines+markers', name='Moving Range (mR)', line=dict(color='#ff7f0e', width=2)))
    fig_mr.add_trace(go.Scatter(x=[2, 30], y=[avg_mr, avg_mr], mode='lines', name=f'Avg mR ({avg_mr:.6f})', line=dict(color='green', dash='dash')))
    fig_mr.add_trace(go.Scatter(x=[2, 30], y=[ucl_mr, ucl_mr], mode='lines', name=f'UCL mR ({ucl_mr:.6f})', line=dict(color='red', dash='dot')))
    
    fig_mr.update_layout(title="Moving Range (mR) Chart — Batch-to-Batch Hardware Jitter", xaxis_title="Batch Pair Index", yaxis_title="Absolute Delta (|X_t - X_{t-1}|)", template="plotly_white")
    st.plotly_chart(fig_mr, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: CPK & HARDWARE VARIANCE MATH
# ---------------------------------------------------------
with tab3:
    st.markdown("### Process Capability ($C_{pk}$) & Hardware Variance Formulations")
    
    st.latex(r"C_{pk} = \min \left( \frac{\text{USL} - \mu}{3\sigma}, \frac{\mu - \text{LSL}}{3\sigma} \right)")
    st.latex(r"\sigma = \frac{\bar{mR}}{d_2} = \frac{\bar{mR}}{1.128}")
    
    st.markdown(
        "#### $2^3$ Factorial ANOVA Variance Decomposition:\n\n"
        "Your doctoral research isolates three structural parameters to damp hardware-induced motion noise:\n"
        "* **Factor A (Pooling Layer):** Global Average Pooling (GAP) vs. Standard Flatten Layer\n"
        "* **Factor B (Weight Decay):** $10^{-4}$ Regularization vs. $10^{-5}$\n"
        "* **Factor C (Frame Downsampling):** Step-K Downsampling vs. Raw Continuous Stream\n\n"
        "**Key Finding:** Coupling Global Average Pooling (GAP) with high-level weight decay ($10^{-4}$) squeezes "
        "activation spikes caused by vehicle vibrations, stabilizing batch capability above $C_{pk} \ge 1.00$ even on low-cost CMOS hardware."
    )

# ---------------------------------------------------------
# TAB 4: ARCHITECTURE BLUEPRINT
# ---------------------------------------------------------
with tab4:
    st.markdown("### Crowdsourced Ingestion Architecture")
    
    diagram_code = (
        "+---------------------------------------------------------------------------------+\n"
        "| CROWDSOURCED DATA INGESTION LAYER                                               |\n"
        "| [ Smartphone Dashcam Streams ] -> [ Heterogeneous Camera Sensors & ISPs ]        |\n"
        "+---------------------------------------------------------------------------------+\n"
        "                                       |\n"
        "                                       v\n"
        "+---------------------------------------------------------------------------------+\n"
        "| LIGHTWEIGHT EDGE INFERENCE ENGINE (MOBILENET V2)                                 |\n"
        "| [ Frozen Feature Extractor ] -> [ GAP Layer ] -> [ Step-K Downsampler ]          |\n"
        "|                                                                                 |\n"
        "| Output: Continuous Logit Verification Confidence Score (X_b)                    |\n"
        "+---------------------------------------------------------------------------------+\n"
        "                                       |\n"
        "                                       v\n"
        "+---------------------------------------------------------------------------------+\n"
        "| ZONE C: BATCH Cpk GOVERNANCE GATE                                               |\n"
        "| Compute: Cpk = min((USL-u)/3s, (u-LSL)/3s) & Monitor mR Control Charts          |\n"
        "|                                                                                 |\n"
        "| IF Cpk >= 1.00 AND OOC == 0: ===> [ INGESTION CERTIFIED -> WRITE TO DATABASE ]  |\n"
        "| ELSE:                         ===> [ INGESTION BLOCKED -> REJECT STREAM ]       |\n"
        "+---------------------------------------------------------------------------------+"
    )
    st.code(diagram_code, language="text")

st.divider()
st.caption("Heterogeneous Sensor Cpk Certifier | Designed by Oladipupo Akin-Tepede (Ph.D. Candidate, LSSBB)")
