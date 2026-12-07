"""
retreinar_final.py
Treina o modelo FINAL do TCC usando somente data/coleta_final.csv
(pulseira final, 2.000 amostras, 500 por movimento).

- Treina com os valores BRUTOS (ACC_X..GYRO_Z em LSB), como no restante do projeto.
- Mesma divisao do TCC: 80/20 estratificada, random_state=42.
- Salva o modelo, as metricas (JSON) e a matriz de confusao (PNG).

Uso (na raiz do projeto, onde fica o retreinar.py):
    python .\\retreinar_final.py

NAO mistura a base antiga: as duas foram coletadas com orientacoes diferentes do sensor.
"""
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

CSV = "data/coleta_final.csv"
# Nome novo para nao sobrescrever o modelo atual. Para o app usar este modelo,
# aponte o caminho em utils/config.py (ou renomeie o arquivo).
MODELO_SAIDA = "modelo_classificador_movimentos_final.pkl"
PASTA_RESULTADOS = "resultados"

COLUNAS = ["ACC_X", "ACC_Y", "ACC_Z", "GYRO_X", "GYRO_Y", "GYRO_Z"]
ALVO = "Movimento_Classificado"
VALIDOS = ["Andar", "Correr", "Sentar", "Levantar"]


def main():
    df = pd.read_csv(CSV)[COLUNAS + [ALVO]]
    df = df[df[ALVO].isin(VALIDOS)].dropna()

    # defesa: remove linhas-marcador (todos os valores = -1)
    marcador = (df[COLUNAS] == -1).all(axis=1)
    if marcador.any():
        print(f"Removendo {int(marcador.sum())} linha(s) marcador (-1).")
        df = df[~marcador]

    print("Amostras por movimento:")
    print(df[ALVO].value_counts().to_string(), f"\nTotal: {len(df)}\n")

    X, y = df[COLUNAS], df[ALVO]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Treino: {len(X_tr)} | Teste: {len(X_te)}\n")

    # ---- Random Forest (modelo final) ----
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)
    pred = rf.predict(X_te)
    acc = accuracy_score(y_te, pred)
    acertos = int((pred == y_te).sum())
    rotulos = sorted(y.unique())
    cm = confusion_matrix(y_te, pred, labels=rotulos)

    print(f"Random Forest: {acc * 100:.2f}% ({acertos}/{len(y_te)})\n")
    print("Matriz de confusao (linhas = real, colunas = previsto)")
    print("ordem:", rotulos)
    print(cm, "\n")
    print(classification_report(y_te, pred, digits=3))

    importancias = {c: float(v) for c, v in zip(COLUNAS, rf.feature_importances_)}
    print("Importancia das variaveis (RF):")
    for nome, valor in sorted(importancias.items(), key=lambda kv: -kv[1]):
        print(f"  {nome:8s} {valor:.3f}")

    # ---- Comparacao com KNN e SVM (hiperparametros padrao, sem normalizacao) ----
    comparacao = {"Random Forest": acc}
    for nome, m in (("KNN", KNeighborsClassifier()), ("SVM", SVC())):
        m.fit(X_tr, y_tr)
        comparacao[nome] = accuracy_score(y_te, m.predict(X_te))
    print("\nComparacao (valores brutos):")
    for nome, valor in comparacao.items():
        print(f"  {nome:14s} {valor * 100:6.2f}%")

    # ---- Salvar modelo, metricas e matriz de confusao ----
    joblib.dump(rf, MODELO_SAIDA)
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)

    metricas = {
        "base": CSV,
        "amostras_total": int(len(df)),
        "amostras_treino": int(len(X_tr)),
        "amostras_teste": int(len(X_te)),
        "rotulos": rotulos,
        "acuracia_rf": acc,
        "acertos_rf": acertos,
        "matriz_confusao_rf": cm.tolist(),
        "relatorio_rf": classification_report(y_te, pred, output_dict=True),
        "importancia_variaveis_rf": importancias,
        "comparacao_acuracia": comparacao,
    }
    caminho_json = os.path.join(PASTA_RESULTADOS, "metricas_rf.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(cm, display_labels=rotulos).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False
        )
        ax.set_title(f"Random Forest - acuracia {acc * 100:.2f}%")
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        fig.tight_layout()
        caminho_png = os.path.join(PASTA_RESULTADOS, "matriz_confusao_rf.png")
        fig.savefig(caminho_png, dpi=150)
        print(f"\nMatriz salva em: {caminho_png}")
    except Exception as e:  # matplotlib ausente ou erro de desenho
        print("\nNao foi possivel salvar a imagem da matriz:", e)

    print(f"Modelo salvo em: {MODELO_SAIDA}")
    print(f"Metricas salvas em: {caminho_json}")


if __name__ == "__main__":
    main()