# Metadata-Based Forensic Analysis for TLS 1.3 and QUIC Traffic

This repository contains the practical implementation for the bachelor thesis:

**Evaluating the Practical Limits of Metadata-Based Forensic Analysis for TLS 1.3 and QUIC Encrypted Traffic**

The project investigates whether encrypted network traffic can still provide useful forensic evidence when payload inspection is unavailable. It uses controlled traffic generation, packet captures, ZEEK-based metadata extraction, Random Forest analysis, and a local Streamlit dashboard to evaluate when metadata evidence is strong enough to support forensic decision making.

## Project Summary

Modern TLS 1.3 and QUIC encrypt payloads and much of the handshake information that older forensic tools relied on. This project focuses on metadata that remains observable:

- Flow duration and inter-arrival timing
- Packet size statistics
- Flow volume and packet counts
- Bytes per second
- QUIC JA4-Q anomaly indicators

Six traffic scenarios are studied:

1. Regular beaconing
2. Jittered beaconing
3. Large exfiltration
4. Small exfiltration
5. Benign baseline browsing
6. QUIC client fingerprint anomaly

The thesis dataset contains 12,000 labelled flows and 14 metadata features. The Random Forest evaluation reported 91.75% overall accuracy and 91.64% five-fold cross-validation mean accuracy. TLS 1.3 traffic was classified more reliably than QUIC traffic, with a 4.68 percentage point visibility gap.

## Boundary Zone Framework

The dashboard uses a forensic boundary-zone framework to decide whether metadata evidence is operationally useful:

| Zone | Threshold | Interpretation |
| --- | --- | --- |
| Success | Confidence or F1 >= 0.85 | Metadata evidence is strong enough to support automated forensic response. |
| Unreliable | 0.60 <= Confidence or F1 < 0.85 | Metadata is useful, but human validation or corroborating evidence is required. |
| Failure | Confidence or F1 < 0.60 | Metadata alone is insufficient. Payload access or additional evidence is required. |

In the dashboard's live flow classifier, the tool reports only the confidence score and forensic zone. It does not present the model output as a definitive attack class.

## Repository Structure

```text
Application/
+-- 1_traffic_generation/
|   +-- benign_baseline.py
|   +-- jittered_beaconing.py
|   +-- large_exfiltration.py
|   +-- quic_client_anomaly.py
|   +-- regular_beaconing.py
|   +-- small_exfiltration.py
+-- 2_captures/
|   +-- scenario*.pcap
+-- 3_metadata_extraction/
|   +-- extract_metadata.py
|   +-- extracted_features.csv
+-- 4_zeek_processing/
|   +-- run_zeek.sh
|   +-- process_zeek_logs.py
|   +-- zeek_logs/
+-- 5_ml_analysis/
|   +-- thesis_ml_analysis.ipynb
|   +-- trained_rf_model.pkl
|   +-- label_encoder.pkl
+-- 6_dashboard/
|   +-- dashboard.py
|   +-- trained_rf_model.pkl
|   +-- label_encoder.pkl
+-- net.py
+-- README.md
```

## Requirements

Python packages:

```bash
pip install -r requirements.txt
```

External tools:

- Python 3.11 or newer recommended
- Npcap on Windows for packet capture with Scapy
- ZEEK 6.0+ for structured metadata extraction
- WSL2, Linux, or macOS for running the ZEEK shell workflow

## Quick Start

Run the dashboard:

```bash
cd 6_dashboard
streamlit run dashboard.py
```

Then open the local Streamlit URL shown in the terminal. By default this is usually:

```text
http://localhost:8501
```

The dashboard reads metadata from:

```text
3_metadata_extraction/extracted_features_zeek.csv
```

If that file is not present, it falls back to:

```text
3_metadata_extraction/extracted_features.csv
```

The dashboard is local by design because forensic network data can be sensitive.

## Reproducing the Pipeline

### 1. Generate Traffic Captures

Each script in `1_traffic_generation/` generates one controlled traffic scenario and captures packets with Scapy.

Example:

```bash
python 1_traffic_generation/regular_beaconing.py
```

Before running these scripts, update the packet capture interface and output paths inside each file for your own machine. On Windows, the interface usually uses an Npcap name such as:

```text
\Device\NPF_{...}
```

Generated captures are stored in `2_captures/`.

### 2. Process PCAP Files with ZEEK

From WSL2, Linux, or macOS:

```bash
cd 4_zeek_processing
chmod +x run_zeek.sh
./run_zeek.sh
```

This processes each PCAP and writes logs under:

```text
4_zeek_processing/zeek_logs/
```

The workflow expects scenario captures in `2_captures/`.

### 3. Build the Feature CSV

After ZEEK logs are created:

```bash
cd 4_zeek_processing
python process_zeek_logs.py
```

This creates:

```text
3_metadata_extraction/extracted_features_zeek.csv
```

An older complementary dpkt extraction script is also included:

```bash
python 3_metadata_extraction/extract_metadata.py
```

If using that script, update its `BASE_DIR` path before running it.

### 4. Train and Evaluate the Model

Open the notebook:

```bash
jupyter notebook 5_ml_analysis/thesis_ml_analysis.ipynb
```

The notebook performs:

- Data loading and cleaning
- Random Forest training
- Cross-validation
- Confusion matrix analysis
- Boundary-zone analysis
- Feature importance analysis
- ROC and AUC analysis
- TLS 1.3 versus QUIC comparison
- Model serialization

### 5. Run the Dashboard

```bash
cd 6_dashboard
streamlit run dashboard.py
```

If Streamlit starts successfully, open:

```text
http://localhost:8501
```

Dashboard sections include:

- Overview metrics
- Boundary zone analysis
- Feature importance
- Confusion matrix
- ROC curves
- TLS 1.3 versus QUIC protocol comparison
- IAT periodicity analysis
- Live metadata confidence and forensic zone assessment
- Scenario explorer

## Using the Live Classifier

The dashboard includes a **Live Classifier** page for testing individual flow metadata values against the trained model.

To use it:

1. Start the dashboard:

   ```bash
   cd 6_dashboard
   streamlit run dashboard.py
   ```

2. Open the dashboard in the browser:

   ```text
   http://localhost:8501
   ```

3. In the left sidebar, select:

   ```text
   Live Classifier
   ```

4. Use the **Load preset** dropdown to choose one of the predefined traffic scenarios, or select manual input and enter your own flow metadata.

5. Review or edit the metadata fields:

   - Temporal / IAT features
   - Packet size features
   - Flow volume features
   - QUIC JA4-Q anomaly flag

6. Click:

   ```text
   Classify Flow
   ```

The live classifier displays:

- **Confidence**: the model's highest probability score for the supplied metadata pattern.
- **Forensic Zone**: the operational reliability zone derived from the confidence score.
- **Metadata Forensic Indicators**: rule-based notes that explain suspicious timing, volume, periodicity, or QUIC fingerprint signals.
- **Feature Analysis**: compact gauges showing how the entered metadata compares with forensic indicators such as regularity, volume, packet size, and QUIC anomaly status.

The live classifier intentionally does not show a predicted attack class. In this six-scenario research setting, the live tool is used as a forensic confidence and boundary-zone assessor, not as a definitive class attribution system.

## Dataset and Model Notes

- The included captures and extracted metadata are from a controlled laboratory environment.
- The trained model is intended for research demonstration and decision-support experiments.
- The boundary-zone framework is the transferable part of the work: real deployments should retrain on local traffic and recalibrate thresholds if assurance requirements differ.
- The live dashboard confidence score should not be treated as an independent forensic conclusion without corroborating evidence.

## GitHub Notes

Packet captures, ZEEK logs, CSV files, notebooks, and model pickle files can be large. If GitHub rejects a push because of file size limits, use Git LFS for large artifacts:

```bash
git lfs install
git lfs track "*.pcap" "*.pkl" "*.csv"
```

Then commit the generated `.gitattributes` file.

## Academic Context

This implementation supports a Riga Technical University bachelor thesis in the Computer Systems study program. The work evaluates the practical limits of metadata-based forensic analysis for TLS 1.3 and QUIC encrypted traffic using a controlled experimental design and an operational dashboard.

## Disclaimer

This project is for academic and defensive forensic research. The traffic generation scripts are intended for controlled lab environments only. Do not run packet capture or traffic generation on networks where you do not have permission.
