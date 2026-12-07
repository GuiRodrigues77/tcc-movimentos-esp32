"""
coletar_final.py
Coleta a base final do TCC com a pulseira pronta: recebe os pacotes UDP do ESP32,
mostra os valores JA CONVERTIDOS (g e graus/s) e salva um CSV com brutos + convertidos.

Uso (feche antes o receptor/outros scripts que usam a porta 5005):
    python .\\data\\coletar_final.py

Saida: data\\coleta_final.csv (acumula; nao apaga o que ja existe)
Colunas: AMOSTRA, ACC_X..GYRO_Z (brutas, para o modelo), Movimento_Classificado,
         ACC_X_g..ACC_Z_g e GYRO_X_dps..GYRO_Z_dps (convertidas, para mostrar)

Suposicoes (confira na primeira execucao, o script imprime o pacote bruto):
  - cada pacote UDP tem seis numeros na ordem: ax, ay, az, gx, gy, gz
    (se vierem outros numeros antes, o script usa os ULTIMOS seis)
  - o ESP32 envia valores BRUTOS; se vierem em g e graus/s, o script detecta e reconverte
"""
import csv
import os
import re
import socket
import time

PORTA = 5005
ARQUIVO = os.path.join("data", "coleta_final.csv")
N_AMOSTRAS = 500          # por movimento (25 s a 20 Hz)
CONTAGEM_S = 5            # segundos para se posicionar antes de cada coleta
ACC_DIV = 16384.0         # +-2 g
GYRO_DIV = 131.0          # +-250 graus/s (igual ao firmware)
MOVIMENTOS = {"1": "Andar", "2": "Correr", "3": "Sentar", "4": "Levantar"}

CAMPOS = ["AMOSTRA", "ACC_X", "ACC_Y", "ACC_Z", "GYRO_X", "GYRO_Y", "GYRO_Z",
          "Movimento_Classificado",
          "ACC_X_g", "ACC_Y_g", "ACC_Z_g", "GYRO_X_dps", "GYRO_Y_dps", "GYRO_Z_dps"]
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def ler_pacote(texto):
    nums = [float(x) for x in NUM.findall(texto)]
    return nums[-6:] if len(nums) >= 6 else None


def para_bruto(v):
    """Devolve seis valores brutos (LSB), mesmo que o ESP32 ja envie em g e graus/s."""
    if max(abs(x) for x in v[:3]) < 20:  # aceleracao em g
        return [round(v[0] * ACC_DIV), round(v[1] * ACC_DIV), round(v[2] * ACC_DIV),
                round(v[3] * GYRO_DIV), round(v[4] * GYRO_DIV), round(v[5] * GYRO_DIV)]
    return [round(x) for x in v]


def converter(b):
    return [b[0] / ACC_DIV, b[1] / ACC_DIV, b[2] / ACC_DIV,
            b[3] / GYRO_DIV, b[4] / GYRO_DIV, b[5] / GYRO_DIV]


def esvaziar(sock):
    sock.setblocking(False)
    try:
        while True:
            sock.recv(4096)
    except (BlockingIOError, OSError):
        pass
    sock.settimeout(3.0)


def contar_existentes():
    contagem = {m: 0 for m in MOVIMENTOS.values()}
    if os.path.exists(ARQUIVO):
        with open(ARQUIVO, newline="", encoding="utf-8") as f:
            for linha in csv.DictReader(f):
                m = linha.get("Movimento_Classificado")
                if m in contagem:
                    contagem[m] += 1
    return contagem


def coletar(sock, movimento):
    for s in range(CONTAGEM_S, 0, -1):
        print(f"  comeca em {s}...", flush=True)
        time.sleep(1)
    esvaziar(sock)
    print(f"  COLETANDO '{movimento}' - repita o movimento ate terminar.")
    linhas = []
    primeiro = True
    t0 = time.time()
    while len(linhas) < N_AMOSTRAS:
        try:
            dados, _ = sock.recvfrom(4096)
        except socket.timeout:
            print("  sem pacotes ha 3 s. Confira o ESP32/Wi-Fi. Coleta cancelada.")
            return None
        texto = dados.decode(errors="ignore").strip()
        if primeiro:
            print(f"  pacote bruto recebido: {texto!r}")
            primeiro = False
        v = ler_pacote(texto)
        if v is None:
            continue
        b = para_bruto(v)
        if all(x == -1 for x in b):  # linha-marcador, nao e leitura real
            continue
        c = converter(b)
        n = len(linhas) + 1
        agora = time.time()
        if n == 1:
            t0 = agora
        linhas.append([n] + b + [movimento] + [round(x, 4) for x in c])
        if n % 20 == 1:
            hz = (n - 1) / (agora - t0) if n > 1 else 0.0
            print(f"  #{n:03d} | {hz:4.1f} Hz | ACC g: X{c[0]:+.3f} Y{c[1]:+.3f} Z{c[2]:+.3f} "
                  f"| GYRO °/s: X{c[3]:+7.2f} Y{c[4]:+7.2f} Z{c[5]:+7.2f}", flush=True)
    dur = time.time() - t0
    print(f"  taxa media real: {(len(linhas) - 1) / dur:.1f} Hz "
          f"({len(linhas)} amostras em {dur:.1f} s; esperado 20 Hz = 25 s)")
    return linhas


def salvar(linhas):
    novo = not os.path.exists(ARQUIVO)
    os.makedirs(os.path.dirname(ARQUIVO), exist_ok=True)
    with open(ARQUIVO, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(CAMPOS)
        w.writerows(linhas)


def resumo(linhas):
    medias = [sum(l[8 + i] for l in linhas) / len(linhas) for i in range(6)]
    print("  media (g e °/s): "
          f"ACC X{medias[0]:+.3f} Y{medias[1]:+.3f} Z{medias[2]:+.3f} | "
          f"GYRO X{medias[3]:+.2f} Y{medias[4]:+.2f} Z{medias[5]:+.2f}")


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", PORTA))
    print(f"Ouvindo UDP na porta {PORTA}. Arquivo: {ARQUIVO}")
    while True:
        cont = contar_existentes()
        print("\nJa coletado:", ", ".join(f"{m}={n}" for m, n in cont.items()))
        print("Escolha: " + " | ".join(f"{k}={m}" for k, m in MOVIMENTOS.items()) + " | s=sair")
        op = input("> ").strip().lower()
        if op == "s":
            break
        if op not in MOVIMENTOS:
            continue
        mov = MOVIMENTOS[op]
        if cont[mov] >= N_AMOSTRAS:
            r = input(f"  '{mov}' ja tem {cont[mov]} amostras. Coletar mais mesmo assim? (s/n) ")
            if r.strip().lower() != "s":
                continue
        input("  Pulseira no pulso, na posicao de sempre. Enter para comecar... ")
        linhas = coletar(sock, mov)
        if linhas:
            salvar(linhas)
            resumo(linhas)
            print(f"  salvo: {len(linhas)} amostras de '{mov}'.")
    print("Fim.")


if __name__ == "__main__":
    main()