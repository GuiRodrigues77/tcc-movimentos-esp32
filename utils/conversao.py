"""Conversão entre valores brutos do MPU6050 (LSB) e unidades físicas (g e °/s).

O modelo é treinado e usado com valores BRUTOS. A conversão serve apenas para
mostrar os dados ao usuário e para receber entradas em unidades físicas.
Escalas iguais às do firmware: ±2 g (16384 LSB/g) e ±250 °/s (131 LSB por °/s).
"""
import pandas as pd

from . import config

ROTULOS_FISICOS = {
    "ACC_X": "ACC_X (g)",
    "ACC_Y": "ACC_Y (g)",
    "ACC_Z": "ACC_Z (g)",
    "GYRO_X": "GYRO_X (°/s)",
    "GYRO_Y": "GYRO_Y (°/s)",
    "GYRO_Z": "GYRO_Z (°/s)",
}


def bruto_para_fisico(df: pd.DataFrame) -> pd.DataFrame:
    """Recebe um DataFrame com as colunas brutas e devolve um novo, em g e °/s.

    Devolve só as seis colunas de sensores (com a unidade no nome); quem chama
    junta a coluna do movimento, se quiser.
    """
    fisico = pd.DataFrame(index=df.index)
    for coluna in config.COLUNAS_ACC:
        fisico[ROTULOS_FISICOS[coluna]] = df[coluna] / config.ACC_LSB_POR_G
    for coluna in config.COLUNAS_GYRO:
        fisico[ROTULOS_FISICOS[coluna]] = df[coluna] / config.GYRO_LSB_POR_DPS
    return fisico


def fisico_para_bruto(valores) -> pd.DataFrame:
    """Converte seis valores [ACC_X, ACC_Y, ACC_Z (g), GYRO_X, GYRO_Y, GYRO_Z (°/s)]
    em valores brutos e devolve um DataFrame de uma linha, com as colunas que o
    modelo espera (pronto para `modelo.predict`)."""
    valores = list(valores)
    if len(valores) != 6:
        raise ValueError("Esperados 6 valores: 3 de aceleração (g) e 3 de giroscópio (°/s).")
    acc = [v * config.ACC_LSB_POR_G for v in valores[:3]]
    gyro = [v * config.GYRO_LSB_POR_DPS for v in valores[3:]]
    brutos = [round(v) for v in acc + gyro]
    return pd.DataFrame([brutos], columns=config.COLUNAS_SENSORES)


def converter_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """Cópia do DataFrame com as colunas de sensores em g e °/s, MANTENDO os nomes
    (ACC_X, GYRO_X...) e as demais colunas. Permite reaproveitar código que usa
    os nomes originais (filtros, estatísticas, gráficos)."""
    saida = df.copy()
    for coluna in config.COLUNAS_ACC:
        saida[coluna] = saida[coluna] / config.ACC_LSB_POR_G
    for coluna in config.COLUNAS_GYRO:
        saida[coluna] = saida[coluna] / config.GYRO_LSB_POR_DPS
    return saida


def com_unidades(df: pd.DataFrame) -> pd.DataFrame:
    """Renomeia as colunas de sensores para incluir a unidade (ex.: ACC_X (g)).
    Só mexe nos nomes; use para exibir tabelas."""
    return df.rename(columns=ROTULOS_FISICOS)


def valores_para_fisico(valores: dict) -> dict:
    """Converte {sensor: valor bruto} em {sensor: valor em g ou °/s} (mesmas chaves)."""
    return {
        sensor: valor
        / (config.ACC_LSB_POR_G if sensor in config.COLUNAS_ACC else config.GYRO_LSB_POR_DPS)
        for sensor, valor in valores.items()
    }


def valores_para_bruto(valores: dict) -> dict:
    """Converte {sensor: valor em g ou °/s} em {sensor: valor bruto (inteiro, como float)}."""
    return {
        sensor: float(
            round(
                valor
                * (config.ACC_LSB_POR_G if sensor in config.COLUNAS_ACC else config.GYRO_LSB_POR_DPS)
            )
        )
        for sensor, valor in valores.items()
    }