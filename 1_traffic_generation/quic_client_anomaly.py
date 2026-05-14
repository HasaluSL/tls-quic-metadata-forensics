"""
Scenario 6 — QUIC Client Anomaly Traffic Generation
=====================================================
Generates QUIC sessions where the observable JA4-Q fingerprint
does NOT match the claimed application (ALPN mismatch + manipulated
transport parameters), captured alongside legitimate QUIC traffic
to provide a within-protocol contrast.

Thesis reference: Section 3.2.2, Table 3.2
Tool: aioquic (QUIC stack) + Scapy (packet capture)
Detection difficulty: Medium

Requirements:
    pip install aioquic scapy

Run on Windows with Npcap installed (npcap.com).
Run on Linux/WSL2 with tcpdump privileges.

NOTE: aioquic must be installed in your Python environment.
The anomaly is produced by overriding the ALPN advertised during
the QUIC Initial handshake to mismatch the actual client behaviour,
which produces a JA4-Q fingerprint inconsistency detectable by ZEEK.
"""

import threading
import time
import asyncio
import ssl
import os
import socket
import struct
import random
from scapy.all import sniff, wrpcap

# ── Configuration ────────────────────────────────────────────────────────────
INTERFACE    = "\\\\Device\\\\NPF_{EDF11C93-5B63-4A47-8379-16A29161FC5B}"  # Windows Npcap
OUTPUT_FILE  = "../2_captures/scenario6_quic_anomaly.pcap"
DURATION     = 1800   # 30 minutes

# Target: a public QUIC-capable server (Cloudflare supports QUIC/HTTP3)
QUIC_HOST    = "cloudflare.com"
QUIC_PORT    = 443

# The anomaly: we claim to be an h3 client (HTTP/3) in the ALPN
# but our transport parameters and cipher preferences match a
# non-browser QUIC stack — producing a JA4-Q mismatch.
LEGITIMATE_ALPN   = ["h3"]           # what a Chrome browser would send
ANOMALOUS_ALPN    = ["h3", "h3-29"]  # plus legacy draft — inconsistent for modern Chrome
# ─────────────────────────────────────────────────────────────────────────────


def capture_traffic():
    """Background thread: captures all packets on the interface."""
    print("[capture] Starting packet capture...")
    packets = sniff(iface=INTERFACE, timeout=DURATION)
    wrpcap(OUTPUT_FILE, packets)
    print(f"[capture] Saved {len(packets)} packets to {OUTPUT_FILE}")


async def send_anomalous_quic_request(host: str, port: int, alpn: list):
    """
    Opens a QUIC connection with manipulated ALPN / transport parameters.
    Uses aioquic's H3Connection but overrides the ClientHello ALPN list
    to produce a JA4-Q fingerprint that doesn't match a known browser.
    """
    try:
        from aioquic.asyncio import connect
        from aioquic.asyncio.protocol import QuicConnectionProtocol
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.h3.connection import H3_ALPN

        # Build a configuration with the manipulated ALPN
        config = QuicConfiguration(
            is_client=True,
            alpn_protocols=alpn,       # anomalous ALPN list
            verify_mode=ssl.CERT_NONE, # no cert validation for lab use
        )

        # Optionally randomise max_datagram_frame_size to further shift
        # observable transport parameters away from Chrome defaults
        config.max_datagram_frame_size = random.choice([0, 1200, 65535])

        async with connect(host, port, configuration=config) as protocol:
            # Just complete the handshake — the anomaly is in the Initial
            # packet, which ZEEK will log to quic.log
            await asyncio.sleep(0.5)
            print(f"[quic] Connected to {host}:{port} with ALPN={alpn}")

    except ImportError:
        print("[quic] aioquic not installed — install with: pip install aioquic")
        print("[quic] Falling back to raw UDP QUIC Initial packet simulation...")
        _send_raw_quic_initial(host, port)
    except Exception as e:
        print(f"[quic] Connection error: {e}")


def _send_raw_quic_initial(host: str, port: int):
    """
    Fallback: sends a minimal QUIC Initial packet over raw UDP.
    Not a full QUIC handshake, but produces observable UDP traffic
    to the QUIC port so ZEEK sees the flow.
    Used when aioquic is unavailable.
    """
    try:
        ip = socket.gethostbyname(host)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(3)

        # Minimal QUIC long header (version 1) — not a valid ClientHello
        # but observable as QUIC traffic by ZEEK
        version = struct.pack(">I", 0x00000001)  # QUIC v1
        dcid_len = b'\x08'
        dcid = os.urandom(8)
        scid_len = b'\x08'
        scid = os.urandom(8)
        # First byte: long header, Initial packet type (0xC0)
        header = b'\xC0' + version + dcid_len + dcid + scid_len + scid
        payload = header + os.urandom(64)

        sock.sendto(payload, (ip, port))
        print(f"[quic-raw] Sent raw QUIC Initial to {host}:{port}")
        sock.close()
    except Exception as e:
        print(f"[quic-raw] Failed: {e}")


def generate_traffic():
    """
    Main traffic loop: alternates between anomalous and legitimate QUIC
    connections so the classifier has both classes in the capture.
    """
    print("[traffic] QUIC Client Anomaly generation started...")
    end_time = time.time() + DURATION
    count = 0

    while time.time() < end_time:
        count += 1
        # Alternate: 2 anomalous for every 1 legitimate
        if count % 3 == 0:
            alpn = LEGITIMATE_ALPN
            label = "legitimate"
        else:
            alpn = ANOMALOUS_ALPN
            label = "ANOMALOUS"

        print(f"[traffic] Connection {count} ({label}) ALPN={alpn}")
        asyncio.run(send_anomalous_quic_request(QUIC_HOST, QUIC_PORT, alpn))

        # Random interval between connections (30–90 s) to vary flow timing
        wait = random.uniform(30, 90)
        if time.time() + wait < end_time:
            time.sleep(wait)
        else:
            break

    print(f"[traffic] Completed {count} QUIC connections.")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Scenario 6: QUIC Client Anomaly")
    print(f"Duration  : {DURATION}s ({DURATION//60} minutes)")
    print(f"Target    : {QUIC_HOST}:{QUIC_PORT}")
    print(f"Output    : {OUTPUT_FILE}")
    print("=" * 60)

    capture_thread = threading.Thread(target=capture_traffic, daemon=True)
    traffic_thread = threading.Thread(target=generate_traffic)

    capture_thread.start()
    time.sleep(2)   # let capture start before generating traffic
    traffic_thread.start()

    traffic_thread.join()
    capture_thread.join(timeout=10)

    print("Scenario 6 complete!")
