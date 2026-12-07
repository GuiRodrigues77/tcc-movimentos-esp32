import pandas as pd
import streamlit as st

from utils import banco, config, conversao, dados, ui

ROTULO = conversao.ROTULOS_FISICOS  # nome do sensor -> nome com unidade

banco.init_db()
modelo = ui.exigir_modelo()
df = ui.exigir_dataset()  # DataSet bruto: é o que o modelo usa
df_fisico = conversao.converter_colunas(df)  # cópia em g e °/s, para avisos e comparações
X_teste, y_teste = ui.exigir_conjunto_teste()
classes = dados.ordem_classes(df)

# Valores iniciais em g e °/s (médias típicas de "Sentar" na base final).
PADRAO = {
    "ACC_X": 0.22, "ACC_Y": 0.32, "ACC_Z": 1.00,
    "GYRO_X": -0.44, "GYRO_Y": -0.50, "GYRO_Z": -0.36,
}
for sensor, valor in PADRAO.items():
    st.session_state.setdefault(f"in_{sensor}", valor)


def sortear():
    escolha = st.session_state.get("classe_amostra", "Qualquer")
    brutos, rotulo = dados.sortear_amostra(
        X_teste, y_teste, None if escolha == "Qualquer" else escolha
    )
    # Os campos mostram g e °/s; guardamos também o valor bruto exato da amostra.
    for sensor, valor in conversao.valores_para_fisico(brutos).items():
        st.session_state[f"in_{sensor}"] = valor
    st.session_state["amostra"] = {"bruto": brutos, "rotulo": rotulo}


st.title("🧪 Teste de classificação")
st.write(
    "Carregue uma amostra real do DataSet ou digite os valores do acelerômetro (em g) "
    "e do giroscópio (em °/s), como aparecem no Monitor Serial do ESP32. "
    "Nesta versão não há leitura automática do ESP32."
)
st.caption(
    "O app converte os valores para os números brutos do sensor antes de classificar, "
    "porque o modelo foi treinado com valores brutos."
)

# --- Amostra do DataSet -----------------------------------------------------
with st.container(border=True):
    st.markdown("**Amostra do DataSet**")
    st.selectbox("Movimento da amostra", ["Qualquer"] + classes, key="classe_amostra")
    st.button("🎲 Sortear amostra do conjunto de teste", on_click=sortear)
    st.caption(
        f"Sorteia entre as {len(X_teste)} amostras de teste, que o modelo não viu no "
        "treinamento. O movimento real só aparece depois de classificar."
    )

# --- Valores dos sensores (em g e °/s) --------------------------------------
col1, col2 = st.columns(2)
with col1:
    st.markdown("### Acelerômetro (g)")
    acc_x = st.number_input(ROTULO["ACC_X"], key="in_ACC_X", step=0.01, format="%.3f")
    acc_y = st.number_input(ROTULO["ACC_Y"], key="in_ACC_Y", step=0.01, format="%.3f")
    acc_z = st.number_input(ROTULO["ACC_Z"], key="in_ACC_Z", step=0.01, format="%.3f")
with col2:
    st.markdown("### Giroscópio (°/s)")
    gyro_x = st.number_input(ROTULO["GYRO_X"], key="in_GYRO_X", step=0.1, format="%.2f")
    gyro_y = st.number_input(ROTULO["GYRO_Y"], key="in_GYRO_Y", step=0.1, format="%.2f")
    gyro_z = st.number_input(ROTULO["GYRO_Z"], key="in_GYRO_Z", step=0.1, format="%.2f")

valores_fisicos = {
    "ACC_X": acc_x, "ACC_Y": acc_y, "ACC_Z": acc_z,
    "GYRO_X": gyro_x, "GYRO_Y": gyro_y, "GYRO_Z": gyro_z,
}
valores_brutos = conversao.valores_para_bruto(valores_fisicos)

fora = dados.fora_da_faixa(df_fisico, valores_fisicos)
if fora:
    linhas = [
        f"- **{ROTULO[f['sensor']]}** = {f['valor']:.3g} "
        f"(no DataSet: de {f['minimo']:.3g} a {f['maximo']:.3g})"
        for f in fora
    ]
    st.warning(
        "Há valores fora da faixa observada no DataSet. O modelo não viu leituras "
        "assim no treinamento, então o resultado pode não ser confiável.\n\n"
        + "\n".join(linhas)
    )

# --- Classificação ----------------------------------------------------------
if st.button("Classificar movimento", type="primary"):
    amostra = st.session_state.get("amostra")
    # A amostra sorteada conta como "do teste" se os campos não foram alterados
    # (tolerância de 1 unidade bruta para arredondamentos).
    veio_do_teste = amostra is not None and all(
        abs(amostra["bruto"][s] - valores_brutos[s]) <= 1 for s in config.COLUNAS_SENSORES
    )
    if veio_do_teste:
        valores_brutos = {s: float(amostra["bruto"][s]) for s in config.COLUNAS_SENSORES}

    entrada = pd.DataFrame([valores_brutos])[config.COLUNAS_SENSORES]
    resultado = str(modelo.predict(entrada)[0])

    real = amostra["rotulo"] if veio_do_teste else None
    # O histórico guarda os valores brutos (os mesmos que o modelo recebeu).
    banco.salvar_predicao(
        valores_brutos,
        resultado,
        origem=banco.ORIGEM_AMOSTRA_TESTE if veio_do_teste else banco.ORIGEM_MANUAL,
        movimento_real=real,
    )

    st.success(f"### Movimento identificado pelo modelo: **{resultado}**")
    if real is not None:
        if real == resultado:
            st.success(f"Movimento real no DataSet: **{real}**. O modelo acertou.")
        else:
            st.error(f"Movimento real no DataSet: **{real}**. O modelo errou.")
    else:
        st.caption("Valores digitados: não há movimento real para comparar.")

    proba = None
    if hasattr(modelo, "predict_proba"):
        try:
            proba = dict(zip([str(c) for c in modelo.classes_], modelo.predict_proba(entrada)[0]))
        except Exception:
            proba = None

    if proba:
        st.markdown("**Votos do modelo por movimento**")
        for classe, p in sorted(proba.items(), key=lambda item: -item[1]):
            st.progress(float(p), text=f"{classe}: {p * 100:.0f}%")
        st.caption(
            "No Random Forest, é a média dos votos das árvores: mostra o quanto elas "
            "concordam, não uma probabilidade calibrada."
        )

    with st.expander("Por que esse resultado?", expanded=True):
        n_arvores = getattr(modelo, "n_estimators", None)
        if proba and n_arvores:
            st.write(
                f"O Random Forest combina {n_arvores} árvores de decisão. "
                f"Cerca de {proba.get(resultado, 0) * 100:.0f}% delas indicaram **{resultado}**."
            )

        st.write("Do valor informado ao valor bruto que o modelo recebe:")
        st.dataframe(
            pd.DataFrame(
                {
                    "Sensor": [ROTULO[s] for s in config.COLUNAS_SENSORES],
                    "Informado (g ou °/s)": [round(valores_fisicos[s], 3) for s in config.COLUNAS_SENSORES],
                    "Bruto enviado ao modelo": [int(valores_brutos[s]) for s in config.COLUNAS_SENSORES],
                }
            ),
            hide_index=True,
        )
        st.caption(
            f"Conversão: acelerômetro × {config.ACC_LSB_POR_G:g} (±2 g) e "
            f"giroscópio × {config.GYRO_LSB_POR_DPS:g} (±250 °/s)."
        )

        comparacao = dados.comparar_com_classe(df_fisico, valores_fisicos, resultado)
        if not comparacao.empty:
            comparacao["Sensor"] = comparacao["Sensor"].map(ROTULO)
            st.write(f"Seus valores comparados com a média de **{resultado}** no DataSet:")
            st.dataframe(comparacao, hide_index=True)
            st.caption(
                "Distância próxima de 0 indica uma leitura típica desse movimento; "
                "valores acima de 2 ou abaixo de -2 são incomuns para ele."
            )