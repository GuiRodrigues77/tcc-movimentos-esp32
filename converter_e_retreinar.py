"""
converter_e_retreinar.py
Converte o dataset bruto (LSB) para g e graus/s e compara RF, SVM e KNN
com valores BRUTOS x CONVERTIDOS, usando a mesma divisao do TCC
(80/20 estratificada, random_state=42).

Uso:
    python converter_e_retreinar.py
    python converter_e_retreinar.py caminho/do/arquivo.csv

AJUSTE se necessario:
  - COL_ACC / COL_GYRO: nomes das colunas no seu CSV
  - COL_LABEL: nome da coluna do movimento (rotulo)
  - Hiperparametros: use os MESMOS do seu retreinar.py original
"""
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

CSV_ENTRADA = sys.argv[1] if len(sys.argv) > 1 else "dataset_movimentos_unificado.csv"
CSV_SAIDA = "dataset_movimentos_convertido.csv"

COL_ACC = ["ACC_X", "ACC_Y", "ACC_Z"]
COL_GYRO = ["GYRO_X", "GYRO_Y", "GYRO_Z"]
COL_LABEL = "Movimento_Classificado"

# Sensibilidade do MPU6050 (confira no firmware)
#   acelerometro +-2 g   -> 16384 LSB/g
#   giroscopio +-250 °/s -> 131 LSB/(°/s)
ACC_DIV = 16384.0
GYRO_DIV = 131.0


def achar_rotulo(df):
    if COL_LABEL:
        return COL_LABEL
    for nome in df.columns:
        if nome.strip().lower() in ("movimento", "label", "classe", "target", "atividade"):
            return nome
    raise SystemExit(f"Nao achei a coluna de rotulo. Colunas: {list(df.columns)}. "
                     "Defina COL_LABEL no topo do script.")


def modelos():
    # Troque pelos hiperparametros do seu treino original, se forem diferentes
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
    }


def avaliar(X, y, titulo):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\n=== {titulo} | treino={len(X_tr)} teste={len(X_te)} ===")
    resultados = {}
    for nome, modelo in modelos().items():
        modelo.fit(X_tr, y_tr)
        pred = modelo.predict(X_te)
        acc = accuracy_score(y_te, pred)
        acertos = int((pred == y_te).sum())
        resultados[nome] = acc
        print(f"{nome:14s} {acc*100:6.2f}%  ({acertos}/{len(y_te)})")
        if nome == "Random Forest":
            rotulos = sorted(y.unique())
            print("\nMatriz de confusao (RF) - linhas = real, colunas = previsto")
            print("ordem:", rotulos)
            print(confusion_matrix(y_te, pred, labels=rotulos))
            print("\n" + classification_report(y_te, pred, digits=3))
    return resultados


def main():
    df = pd.read_csv(CSV_ENTRADA)
    col_y = achar_rotulo(df)
    features = COL_ACC + COL_GYRO
    faltando = [c for c in features if c not in df.columns]
    if faltando:
        raise SystemExit(f"Colunas nao encontradas: {faltando}. Colunas do CSV: {list(df.columns)}")

    # Remove linhas-marcador (todos os seis valores iguais a -1, como a amostra 0)
    marcador = (df[COL_ACC + COL_GYRO] == -1).all(axis=1)
    if marcador.any():
        print(f"Removendo {int(marcador.sum())} linha(s) marcador (valores todos -1): "
              f"AMOSTRA {df.loc[marcador].iloc[:, 0].tolist()}")
        df = df[~marcador].reset_index(drop=True)

    print(f"Lido: {CSV_ENTRADA} | {len(df)} linhas | rotulo = '{col_y}'")
    print(df[col_y].value_counts().to_string())

    y = df[col_y]
    X_bruto = df[features].copy()

    # Conversao para unidades fisicas
    X_conv = X_bruto.copy()
    X_conv[COL_ACC] = X_conv[COL_ACC] / ACC_DIV
    X_conv[COL_GYRO] = X_conv[COL_GYRO] / GYRO_DIV

    # Salva CSV convertido (o original nao e alterado)
    saida = X_conv.copy()
    saida[col_y] = y.values
    saida.to_csv(CSV_SAIDA, index=False)
    print(f"\nCSV convertido salvo em: {CSV_SAIDA}")

    # Medias por classe, ja convertidas (util para slides e falas)
    print("\nMedia por classe (convertido):")
    print(saida.groupby(col_y)[features].mean().round(3).to_string())

    # Checagem de faixa: valores brutos devem caber em int16
    fora = (X_bruto.abs() > 32767).sum().sum()
    print(f"\nValores brutos fora da faixa int16: {fora} (esperado: 0)")

    r_bruto = avaliar(X_bruto, y, "BRUTO (LSB)")
    r_conv = avaliar(X_conv, y, "CONVERTIDO (g e °/s)")

    print("\n=== RESUMO ===")
    print(f"{'Modelo':14s} {'Bruto':>8s} {'Convertido':>11s}")
    for nome in r_bruto:
        print(f"{nome:14s} {r_bruto[nome]*100:7.2f}% {r_conv[nome]*100:10.2f}%")
    print("\nUse no TCC apenas os numeros impressos aqui.")


if __name__ == "__main__":
    main()
