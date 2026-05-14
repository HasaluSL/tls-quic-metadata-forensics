import threading
import time
import os
import requests
import urllib3
from scapy.all import sniff, wrpcap

urllib3.disable_warnings()

INTERFACE = "\\Device\\NPF_{EDF11C93-5B63-4A47-8379-16A29161FC5B}"
OUTPUT_FILE = "../2_captures/scenario3_large_exfiltration.pcap"
DURATION = 1800  # 30 minutes is enough for large transfer

def capture_traffic():
    print("Capture started...")
    packets = sniff(iface=INTERFACE, timeout=DURATION)
    wrpcap(OUTPUT_FILE, packets)
    print(f"Capture saved to {OUTPUT_FILE}")

def generate_traffic():
    print("Creating large file (15MB)...")
    # Create a dummy 15MB file
    large_data = os.urandom(15 * 1024 * 1024)
    
    print("Sending large file (simulating exfiltration)...")
    try:
        # Upload to a test endpoint - httpbin.org accepts POST data
        response = requests.post(
            "https://httpbin.org/post",
            data=large_data,
            verify=False,
            timeout=120
        )
        print(f"Transfer complete, status: {response.status_code}")
    except Exception as e:
        print(f"Transfer failed: {e}")

capture_thread = threading.Thread(target=capture_traffic)
traffic_thread = threading.Thread(target=generate_traffic)

capture_thread.start()
time.sleep(2)
traffic_thread.start()

traffic_thread.join()
capture_thread.join()

print("Scenario 3 complete!")