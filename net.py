from scapy.all import get_if_list, get_if_addr

for iface in get_if_list():
    ip = get_if_addr(iface)
    print(f"{ip:20s} → {iface}")