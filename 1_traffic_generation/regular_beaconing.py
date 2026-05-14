import threading
import time
import requests
import urllib3
from scapy.all import sniff, wrpcap

urllib3.disable_warnings()

INTERFACE = "\\Device\\NPF_{EDF11C93-5B63-4A47-8379-16A29161FC5B}"
OUTPUT_FILE = r"C:\Users\admin\Downloads\2026\February\Ayodya akka\Dawini Research\thesis_lab\2_captures\scenario1_regular_beaconing.pcap"
DURATION = 600  # run for 10 minutes (600 seconds)

captured_packets = []

def capture_traffic():
    """Runs in background, captures all packets"""
    print("Capture started...")
    packets = sniff(iface=INTERFACE, timeout=DURATION)
    wrpcap(OUTPUT_FILE, packets)
    print(f"Capture saved to {OUTPUT_FILE}")

def generate_traffic():
    """Generates regular beaconing traffic"""
    print("Traffic generation started...")
    target = "https://www.google.com"  # public site as beacon target
    count = 0
    end_time = time.time() + DURATION
    
    while time.time() < end_time:
        try:
            requests.get(target, verify=False, timeout=5)
            count += 1
            print(f"Beacon {count} sent at {time.strftime('%H:%M:%S')}")
        except Exception as e:
            print(f"Request failed: {e}")
        time.sleep(60)  # exactly every 60 seconds

# Run both simultaneously
capture_thread = threading.Thread(target=capture_traffic)
traffic_thread = threading.Thread(target=generate_traffic)

capture_thread.start()
time.sleep(2)  # small delay so capture starts first
traffic_thread.start()

traffic_thread.join()
capture_thread.join()

print("Scenario 1 complete!")