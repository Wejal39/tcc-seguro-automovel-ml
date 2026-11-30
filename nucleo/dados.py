"""Leitura e preparação das bases (AUTOSEG e fraude)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import config as cfg


# ----------------------------------------------------------------------------
# AUTOSEG
# ----------------------------------------------------------------------------
def _contar_linhas(caminho) -> int:
    with open(caminho, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 24), b""))


def carregar_autoseg(caminho=None, verbose: bool = True) -> pd.DataFrame:
    """Lê o CSV com on_bad_lines='warn' e registra quantas linhas foram descartadas."""
    caminho = caminho or cfg.ARQ_AUTOSEG
    if not caminho.exists():
        raise FileNotFoundError(
            f"Não encontrei {caminho}. Copie dataset_autoseg.csv para a pasta dados/ "
            "ou defina a variável de ambiente TCC_DADOS_DIR."
        )
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        df = pd.read_csv(caminho, sep=",", on_bad_lines="warn", low_memory=False)
    df.columns = df.columns.str.lower()

    linhas_arquivo = _contar_linhas(caminho) - 1  # sem cabeçalho
    descartadas = max(linhas_arquivo - len(df), 0)
    info = {
        "linhas_no_arquivo": int(linhas_arquivo),
        "linhas_lidas": int(len(df)),
        "linhas_descartadas_on_bad_lines": int(descartadas),
        "avisos_parser": len(avisos),
    }
    df.attrs["leitura"] = info
    if verbose:
        print("Leitura do AUTOSEG:", info)
    return df


def tratar_idade(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Converte as faixas textuais de idade em ordinal (1..5) + flag de não informado.

    Substitui pd.to_numeric(errors='coerce'), que transformava 100% da coluna em NaN.
    """
    if verbose:
        print("value_counts de 'idade' (antes do mapeamento):")
        print(df["idade"].value_counts(dropna=False).to_string())
    idade_ord = df["idade"].map(cfg.MAPA_IDADE)
    nao_mapeadas = df.loc[idade_ord.isna(), "idade"].value_counts(dropna=False)
    if verbose and len(nao_mapeadas):
        print("Valores tratados como NÃO INFORMADOS (idade_ord=0, idade_nao_inf=1):")
        print(nao_mapeadas.to_string())
    df["idade_nao_inf"] = idade_ord.isna().astype(np.int8)
    df["idade_ord"] = idade_ord.fillna(0).astype(np.int8)
    return df


def preparar_precificacao(df: pd.DataFrame, verbose: bool = True):
    """Monta (base, X, y, w, grupos, tempo) para a precificação sem vazamento.

    y = premio_medio = premio1 / exposicao1  (prêmio por unidade de exposição)
    w = exposicao1                           (sample_weight em fit e métricas)
    Linhas com alvo inválido são DESCARTADAS (nada de y.fillna(mediana)).
    """
    assert cfg.COL_PREMIO in df.columns, f"coluna '{cfg.COL_PREMIO}' ausente no CSV"
    assert cfg.COL_EXPOSICAO in df.columns, f"coluna '{cfg.COL_EXPOSICAO}' ausente no CSV"

    n0 = len(df)
    mask = (df[cfg.COL_EXPOSICAO] > 0) & (df[cfg.COL_PREMIO] > 0)
    mask &= np.isfinite(df[cfg.COL_EXPOSICAO]) & np.isfinite(df[cfg.COL_PREMIO])
    base = df.loc[mask].copy()
    if verbose:
        print(f"Filtro exposicao1>0 e premio1>0: {n0 - len(base)} de {n0} linhas descartadas")

    base = tratar_idade(base, verbose=verbose)

    # ano_modelo = 0 não é um ano válido -> NaN, imputado DENTRO do Pipeline (só no treino)
    n_ano0 = int((base["ano_modelo"] <= 0).sum())
    base.loc[base["ano_modelo"] <= 0, "ano_modelo"] = np.nan
    if verbose:
        print(f"ano_modelo <= 0 convertido em NaN (imputação no Pipeline): {n_ano0} linhas")

    base["premio_medio"] = base[cfg.COL_PREMIO] / base[cfg.COL_EXPOSICAO]

    X = base[colunas_features()].copy()
    for c in cfg.VARS_CATEGORICAS + ([cfg.COL_GRUPO] if cfg.USAR_COD_MODELO else []):
        if c in X.columns:
            X[c] = X[c].fillna("NA").astype(str)
    checar_sem_vazamento(X.columns)

    y = base["premio_medio"].astype(float)
    w = base[cfg.COL_EXPOSICAO].astype(float)
    grupos = base[cfg.COL_GRUPO].astype(str) if cfg.COL_GRUPO in base else None
    tempo = base[cfg.COL_TEMPO].astype(str) if cfg.COL_TEMPO in base else None
    return base, X, y, w, grupos, tempo


def colunas_features(incluir_regiao: bool = True, incluir_sexo: bool = True) -> list[str]:
    cats = [c for c in cfg.VARS_CATEGORICAS
            if (incluir_regiao or c != "regiao") and (incluir_sexo or c != "sexo")]
    cols = cats + list(cfg.VARS_NUMERICAS)
    if cfg.USAR_COD_MODELO:
        cols.append(cfg.COL_GRUPO)
    return cols


def checar_sem_vazamento(colunas) -> None:
    ruins = [c for c in colunas
             if c in cfg.COLS_PROIBIDAS or any(c.startswith(p) for p in cfg.PADROES_VAZAMENTO)]
    assert not ruins, f"Vazamento: colunas proibidas em X -> {ruins}"


# ----------------------------------------------------------------------------
# Fraude
# ----------------------------------------------------------------------------
COLS_ID_FRAUDE = ["policy_number", "policy_bind_date", "incident_date", "incident_location"]


def carregar_fraude(caminho=None):
    """Lê a planilha de fraude. NÃO lê sinistros_fatais.csv (fora do fluxo de modelagem)."""
    caminho = caminho or cfg.ARQ_FRAUDE
    if not caminho.exists():
        raise FileNotFoundError(f"Não encontrei {caminho}.")
    df = pd.read_excel(caminho)
    df = df.replace("?", np.nan)
    df["fraud_reported"] = df["fraud_reported"].map({"Y": 1, "N": 0})
    df = df.dropna(subset=["fraud_reported"])
    y = df["fraud_reported"].astype(int)
    valores = df["total_claim_amount"].astype(float)
    X = df.drop(columns=["fraud_reported"] + [c for c in COLS_ID_FRAUDE if c in df.columns])
    X = X.dropna(axis=1, how="all")  # ex.: coluna vazia "_c39" do Kaggle
    return X, y, valores
