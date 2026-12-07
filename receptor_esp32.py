import socket
import joblib
import pandas as pd
from collections import deque, Counter

COLUNAS = ['ACC_X', 'ACC_Y', 'ACC_Z', 'GYRO_X', 'GYRO_Y', 'GYRO_Z']

modelo = joblib.load('modelo_classificador_movimentos_v2.pkl')

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
print("Aguardando dados do ESP32...")

ultimas = deque(maxlen=25)
contador = 0

while True:
    msg, _ = sock.recvfrom(1024)
    try:
        v = [float(x) for x in msg.decode().split(",")]
    except ValueError:
        continue
    if len(v) != 7:
        continue

    amostra = pd.DataFrame([v[1:]], columns=COLUNAS)
    ultimas.append(modelo.predict(amostra)[0])

    contador += 1
    if contador % 10 == 0 and len(ultimas) == ultimas.maxlen:
        mov = Counter(ultimas).most_common(1)[0][0]
        print(f"{mov:10s} | {v[1]:8.0f} {v[2]:8.0f} {v[3]:8.0f} | {v[4]:8.0f} {v[5]:8.0f} {v[6]:8.0f}")
