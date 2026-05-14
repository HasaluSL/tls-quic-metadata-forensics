#!/usr/bin/env bash
# =============================================================================
# run_zeek.sh — Process all thesis pcap captures through ZEEK
# =============================================================================
# Thesis reference: Section 3.2.4 (Metadata Feature Extraction via ZEEK)
#
# ZEEK produces three log files per pcap that feed the ML pipeline:
#   conn.log  — per-flow 5-tuple statistics (bytes, packets, duration, IATs)
#   ssl.log   — TLS handshake metadata: JA3, JA4 fingerprints, SNI, ALPN
#   quic.log  — QUIC-specific fields: Connection ID, ALPN, transport params
#               used to compute the JA4-Q fingerprint anomaly indicator
#
# Prerequisites:
#   - ZEEK 6.0+ installed (sudo apt install zeek OR brew install zeek)
#   - Run from WSL2 on Windows, or natively on Linux/macOS
#   - pcap files must be in ../2_captures/ relative to this script
#
# Usage:
#   chmod +x run_zeek.sh
#   ./run_zeek.sh
#
# Output:
#   Each scenario gets its own subfolder under zeek_logs/
#   e.g. zeek_logs/scenario1_regular_beaconing/conn.log
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAPTURES_DIR="$SCRIPT_DIR/../2_captures"
LOGS_DIR="$SCRIPT_DIR/zeek_logs"

# Map pcap files to scenario names
declare -A SCENARIOS=(
    ["scenario1_regular_beaconing.pcap"]="scenario1_regular_beaconing"
    ["scenario2_jittered_beaconing.pcap"]="scenario2_jittered_beaconing"
    ["scenario3_large_exfiltration.pcap"]="scenario3_large_exfiltration"
    ["scenario4_small_exfiltration.pcap"]="scenario4_small_exfiltration"
    ["scenario5_benign.pcap"]="scenario5_benign"
    ["scenario6_quic_anomaly.pcap"]="scenario6_quic_anomaly"
)

# ── Verify ZEEK is available ─────────────────────────────────────────────────
if ! command -v zeek &> /dev/null; then
    echo "[ERROR] ZEEK not found. Install with:"
    echo "  Ubuntu/WSL2: sudo apt update && sudo apt install zeek"
    echo "  macOS:       brew install zeek"
    exit 1
fi

ZEEK_VERSION=$(zeek --version 2>&1 | head -1)
echo "[info] Using $ZEEK_VERSION"
echo "[info] Captures dir: $CAPTURES_DIR"
echo "[info] Logs dir:     $LOGS_DIR"
echo ""

mkdir -p "$LOGS_DIR"

# ── Process each pcap ────────────────────────────────────────────────────────
for PCAP_NAME in "${!SCENARIOS[@]}"; do
    PCAP_PATH="$CAPTURES_DIR/$PCAP_NAME"
    SCENARIO_NAME="${SCENARIOS[$PCAP_NAME]}"
    OUT_DIR="$LOGS_DIR/$SCENARIO_NAME"

    if [ ! -f "$PCAP_PATH" ]; then
        echo "[skip] $PCAP_NAME — file not found, skipping"
        continue
    fi

    echo "[processing] $PCAP_NAME → $OUT_DIR"
    mkdir -p "$OUT_DIR"

    # Run ZEEK on the pcap, outputting all logs to the scenario subfolder
    # -r: read from pcap file
    # LogDir: redirect all log output
    # We load the standard site/local policy plus the quic package
    (
        cd "$OUT_DIR"
        zeek -r "$PCAP_PATH" \
             LogAscii::use_json=T \
             Log::default_logdir="$OUT_DIR" \
             2>&1 | tail -5
    )

    # Report which logs were created
    CREATED=$(ls "$OUT_DIR"/*.log 2>/dev/null | xargs -I{} basename {} | tr '\n' ' ')
    echo "  → logs created: $CREATED"

    # Check for key logs
    for KEY_LOG in conn.log ssl.log; do
        if [ ! -f "$OUT_DIR/$KEY_LOG" ]; then
            echo "  [warn] $KEY_LOG not found — may be empty capture or parsing error"
        fi
    done

    if [ ! -f "$OUT_DIR/quic.log" ]; then
        echo "  [info] quic.log not present (no QUIC traffic in this scenario, or ZEEK < 6.0)"
    else
        QUIC_LINES=$(wc -l < "$OUT_DIR/quic.log")
        echo "  [quic] quic.log: $QUIC_LINES entries"
    fi

    echo ""
done

echo "=== ZEEK processing complete ==="
echo "Run python process_zeek_logs.py next to build the feature CSV."
