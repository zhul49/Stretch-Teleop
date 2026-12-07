#!/usr/bin/env python3
"""Send a one-off message to the Quest page through quest_server.py's status port: python3 page_cmd.py reload"""
import json, socket, sys
msg = {"type": sys.argv[1] if len(sys.argv) > 1 else "reload"}
socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(json.dumps(msg).encode(), ("127.0.0.1", int(sys.argv[2]) if len(sys.argv) > 2 else 5919))
print("sent", msg)
