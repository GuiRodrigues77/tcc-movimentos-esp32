import socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
for _ in range(5):
    msg, _ = sock.recvfrom(1024)
    print(msg.decode())