"""Base de precificação preparada uma única vez e reutilizada por todos os scripts.

Garante que 01, 02, 03 e 04 usem exatamente o mesmo alvo, peso e divisão
treino/teste. O cache fica em resultados/cache/ (apague-o para reprocessar).
"""
from __future__ import annotations

import pandas as pd

import config as cfg
from nucleo import dados, split
from nucleo.modelos import salvar_json


def obter_base(forcar: bool = False) -> dict:
    cache = cfg.RESULTADOS / "cache" / f"base_precificacao_{cfg.ESTRATEGIA_SPLIT}.pkl"
    if cache.exists() and not forcar:
        print(f"Usando base em cache: {cache.name}")
        return pd.read_pickle(cache)

    df = dados.carregar_autoseg()
    leitura = df.attrs.get("leitura", {})
    base, X, y, w, grupos, tempo = dados.preparar_precificacao(df)
    del df
    tr, te = split.dividir(X, grupos=grupos, tempo=tempo)

    pacote = {
        "X_treino": X.iloc[tr], "X_teste": X.iloc[te],
        "y_treino": y.iloc[tr], "y_teste": y.iloc[te],
        "w_treino": w.iloc[tr], "w_teste": w.iloc[te],
        "g_treino": grupos.iloc[tr] if grupos is not None else None,
        "premio_treino": base[cfg.COL_PREMIO].iloc[tr], "premio_teste": base[cfg.COL_PREMIO].iloc[te],
        "estrategia_split": cfg.ESTRATEGIA_SPLIT,
    }
    cfg.criar_pastas()
    salvar_json({
        "leitura_csv": leitura,
        "linhas_validas_apos_filtro": int(len(X)),
        "estrategia_split": cfg.ESTRATEGIA_SPLIT,
        "n_treino": int(len(tr)), "n_teste": int(len(te)),
        "grupos_distintos_treino": int(pacote["g_treino"].nunique()) if grupos is not None else None,
        "colunas_X": list(X.columns),
    }, cfg.RESULTADOS / "precificacao_preparacao.json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(pacote, cache)
    return pacote


def tipos_colunas(X: pd.DataFrame):
    nums = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cats = [c for c in X.columns if c not in nums]
    return cats, nums
