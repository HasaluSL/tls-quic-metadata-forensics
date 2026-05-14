import dpkt
import socket
import pandas as pd
import os
from collections import defaultdict


# This makes all paths work regardless of where you run the script from
BASE_DIR = r"C:\Users\admin\Downloads\2026\February\Ayodya akka\Dawini Research\thesis_lab"
CAPTURES_DIR = os.path.join(BASE_DIR, "2_captures")

def extract_features_from_pcap(pcap_file, label):
    """
    Extracts metadata features from a pcap file.
    Mirrors the features in thesis Table 7.
    """
    flows = defaultdict(list)
    
    print(f"Processing {pcap_file}...")
    
    with open(pcap_file, 'rb') as f:
        try:
            pcap = dpkt.pcap.Reader(f)
            
            for timestamp, buf in pcap:
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                    
                    if not isinstance(eth.data, dpkt.ip.IP):
                        continue
                    
                    ip = eth.data
                    
                    if not isinstance(ip.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                        continue
                    
                    transport = ip.data
                    
                    # Create flow key (5-tuple)
                    src_ip = socket.inet_ntoa(ip.src)
                    dst_ip = socket.inet_ntoa(ip.dst)
                    proto = 'TCP' if isinstance(transport, dpkt.tcp.TCP) else 'UDP'
                    flow_key = (src_ip, dst_ip, transport.sport, transport.dport, proto)
                    
                    # Store packet info
                    flows[flow_key].append({
                        'timestamp': timestamp,
                        'pkt_size': len(buf),
                        'payload_size': len(transport.data),
                        'proto': proto
                    })
                    
                except Exception:
                    continue
                    
        except Exception as e:
            print(f"Error reading {pcap_file}: {e}")
            return []
    
    # Now compute per-flow features
    records = []
    
    for flow_key, packets in flows.items():
        if len(packets) < 2:
            continue
        
        src_ip, dst_ip, sport, dport, proto = flow_key
        timestamps = [p['timestamp'] for p in packets]
        sizes = [p['pkt_size'] for p in packets]
        
        # Inter-arrival times
        iats = [timestamps[i+1] - timestamps[i] 
                for i in range(len(timestamps)-1)]
        
        record = {
            # Basic flow info
            'label': label,
            'protocol': proto,
            'src_port': sport,
            'dst_port': dport,
            
            # --- TEMPORAL FEATURES (Table 7) ---
            'flow_duration': timestamps[-1] - timestamps[0],
            'mean_iat': pd.Series(iats).mean(),
            'std_iat': pd.Series(iats).std(),
            'min_iat': pd.Series(iats).min(),
            'max_iat': pd.Series(iats).max(),
            
            # --- PACKET SIZE FEATURES (Table 7) ---
            'mean_pkt_size': pd.Series(sizes).mean(),
            'std_pkt_size': pd.Series(sizes).std(),
            'min_pkt_size': pd.Series(sizes).min(),
            'max_pkt_size': pd.Series(sizes).max(),
            'total_bytes': sum(sizes),
            
            # --- FLOW CHARACTERISTICS (Table 7) ---
            'packet_count': len(packets),
            'bytes_per_second': sum(sizes) / max(
                timestamps[-1] - timestamps[0], 0.001),
            
            # --- PERIODICITY (Table 7) ---
            # Coefficient of variation of IAT
            # Low value = very regular (beaconing)
            # High value = irregular (normal browsing)
            'iat_cv': (pd.Series(iats).std() / 
                      max(pd.Series(iats).mean(), 0.001)),
        }
        
        records.append(record)
    
    print(f"  Extracted {len(records)} flows from {os.path.basename(pcap_file)}")
    return records


# ---- MAIN EXECUTION ----

# Map your pcap files to their labels
scenarios = {
    os.path.join(CAPTURES_DIR, 'scenario1_regular_beaconing.pcap'): 'regular_beaconing',
    os.path.join(CAPTURES_DIR, 'scenario2_jittered_beaconing.pcap'): 'jittered_beaconing',
    os.path.join(CAPTURES_DIR, 'scenario3_large_exfiltration.pcap'): 'large_exfiltration',
    os.path.join(CAPTURES_DIR, 'scenario4_small_exfiltration.pcap'): 'small_exfiltration',
    os.path.join(CAPTURES_DIR, 'scenario5_benign.pcap'): 'benign',
}

all_records = []

for pcap_file, label in scenarios.items():
    if os.path.exists(pcap_file):
        records = extract_features_from_pcap(pcap_file, label)
        all_records.extend(records)
    else:
        print(f"File not found: {pcap_file} — skipping")

# Save to CSV
df = pd.DataFrame(all_records)
df.to_csv('extracted_features.csv', index=False)

print(f"\nDone! Total flows extracted: {len(df)}")
print(f"Class distribution:\n{df['label'].value_counts()}")
print(f"\nSaved to extracted_features.csv")
print(f"\nFeature preview:\n{df.head()}")