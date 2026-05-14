import threading
import time
import random
import requests
import urllib3
from scapy.all import sniff, wrpcap

urllib3.disable_warnings()

INTERFACE = "\\Device\\NPF_{EDF11C93-5B63-4A47-8379-16A29161FC5B}"
OUTPUT_FILE = "../2_captures/scenario5_benign.pcap"
DURATION = 3600

# Normal websites a student would browse
SITES = [
    "https://www.google.com",
    "https://www.wikipedia.org",
    "https://www.github.com",
    "https://www.stackoverflow.com",
    "https://www.bbc.com",
    "https://www.youtube.com",
    "https://www.reddit.com",
    "https://www.cloudflare.com",
]

def capture_traffic():
    print("Capture started...")
    packets = sniff(iface=INTERFACE, timeout=DURATION)
    wrpcap(OUTPUT_FILE, packets)
    print(f"Capture saved to {OUTPUT_FILE}")

def generate_traffic():
    print("Simulating normal browsing...")
    end_time = time.time() + DURATION
    count = 0
    
    while time.time() < end_time:
        site = random.choice(SITES)
        try:
            requests.get(site, timeout=10, verify=False)
            count += 1
            print(f"Visited {site} ({count} total)")
        except Exception as e:
            print(f"Could not reach {site}: {e}")
        
        # Normal human browsing pace
        time.sleep(random.uniform(5, 25))

capture_thread = threading.Thread(target=capture_traffic)
traffic_thread = threading.Thread(target=generate_traffic)

capture_thread.start()
time.sleep(2)
traffic_thread.start()

traffic_thread.join()
capture_thread.join()

print("Scenario 5 complete!")