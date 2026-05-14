import threading
import time
import random
import requests
import urllib3
from scapy.all import sniff, wrpcap

urllib3.disable_warnings()

INTERFACE = "\\Device\\NPF_{EDF11C93-5B63-4A47-8379-16A29161FC5B}"
OUTPUT_FILE = "../2_captures/scenario2_jittered_beaconing.pcap"
DURATION = 3600

def capture_traffic():
    print("Capture started...")
    packets = sniff(iface=INTERFACE, timeout=DURATION)
    wrpcap(OUTPUT_FILE, packets)
    print(f"Capture saved to {OUTPUT_FILE}")

def generate_traffic():
    print("Jittered beaconing started...")
    target = "https://www.google.com"
    count = 0
    end_time = time.time() + DURATION
    
    while time.time() < end_time:
        try:
            requests.get(target, verify=False, timeout=5)
            count += 1
            jitter = random.uniform(-15, 15)
            wait = 60 + jitter
            print(f"Beacon {count} sent, next in {wait:.1f}s")
        except Exception as e:
            print(f"Request failed: {e}")
            wait = 60
        
        if time.time() + wait < end_time:
            time.sleep(wait)
        else:
            break

capture_thread = threading.Thread(target=capture_traffic)
traffic_thread = threading.Thread(target=generate_traffic)

capture_thread.start()
time.sleep(2)
traffic_thread.start()

traffic_thread.join()
capture_thread.join()

print("Scenario 2 complete!")