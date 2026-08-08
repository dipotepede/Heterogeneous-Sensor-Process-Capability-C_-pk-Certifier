# Heterogeneous-Sensor-Process-Capability-C_-pk-Certifier

An interactive AI telemetry prototype demonstrating batch $C_{pk}$ capability certification and $I\text{-}mR$ governance for crowdsourced mobile camera feeds. Built with MobileNetV2 and Global Average Pooling (GAP), it uses $3.0\sigma$ quality gates to block corrupted sensor video streams before writing to municipal databases.

🚀 **Live Interactive Prototype:** [https://heterogeneous-sensor-process-capability.streamlit.app/](https://heterogeneous-sensor-process-capability.streamlit.app/)

---

## Key Features

* **Batch $C_{pk}$ Capability Certification:** Evaluates real-time process capability ($C_{pk}$) across heterogeneous mobile camera feeds to ensure telemetry quality meets statistical standards.
* **Automated $3.0\sigma$ Quality Interlock:** Enforces a strict $3.0\sigma$ statistical filter that automatically rejects corrupted, degraded, or out-of-control video frames before database ingestion.
* **Shewhart $I\text{-}mR$ Telemetry Control:** Tracks individual feature intensity ($I$) and moving ranges ($mR$) across multi-device sensor streams to identify non-random optical variance.
* **Architectural Integrity (GAP Enforcement):** Built on MobileNetV2 with Global Average Pooling (GAP) layers to maintain spatial feature representation while minimizing parameter overhead for edge processing.
* **Municipal Data Governance:** Prevents noisy, uncalibrated crowdsourced video feeds from polluting centralized municipal analytics systems.

---

## Tech Stack & Architecture

* **Core Engine & Deep Learning:** Python, PyTorch (MobileNetV2 with GAP Architecture), OpenCV (Video Stream Ingestion).
* **Quality & Capability Analytics:** NumPy, pandas, Minitab-aligned $I\text{-}mR$ Control Logic & $C_{pk}$ Capability Certification Engine.
* **Visualization & Interface:** Streamlit, Plotly / Matplotlib.
* **Deployment & Hosting:** Streamlit Community Cloud (CI/CD auto-deploy).

---

## Getting Started (Local Development)

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/Heterogeneous-Sensor-Process-Capability-C_-pk-Certifier.git](https://github.com/your-username/Heterogeneous-Sensor-Process-Capability-C_-pk-Certifier.git)
   cd Heterogeneous-Sensor-Process-Capability-C_-pk-Certifier
