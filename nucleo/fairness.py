"""Precificação sem efeito direto de uma variável sensível (sexo, regiao).

Ideia: o modelo é treinado COM a variável (para não deixar o efeito dela vazar
para outras variáveis correlacionadas de forma descontrolada); na hora de cotar,
cada segurado recebe a média das previsões obtidas fixando a variável em cada
categoria, ponderada pela proporção (em exposição) daquela categoria na carteira
de TREINO. Assim, dois segurados idênticos exceto pelo sexo pagam o mesmo preço.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def proporcoes_carteira(X_treino: pd.DataFrame, w_treino, variavel: str) -> pd.Series:
    w = pd.Series(np.asarray(w_treino, float), index=X_treino.index)
    p = w.groupby(X_treino[variavel]).sum()
    return p / p.sum()


def preco_sem_variavel(pipe, X: pd.DataFrame, variavel: str, proporcoes: pd.Series,
                       aplicar_em=None) -> np.ndarray:
    """Preço sem efeito direto de `variavel`.

    aplicar_em: lista de categorias entre as quais a neutralização é feita
    (ex.: ['F', 'M'] para sexo). Só as linhas dessas categorias são neutralizadas,
    com as proporções renormalizadas entre elas; as demais (ex.: 'J' = pessoa
    jurídica, '0' = sem informação) mantêm o preço original do modelo.
    """
    preco = np.asarray(pipe.predict(X), dtype=float)
    if aplicar_em is not None:
        proporcoes = proporcoes[proporcoes.index.isin(aplicar_em)]
        proporcoes = proporcoes / proporcoes.sum()
        mask = X[variavel].isin(aplicar_em).to_numpy()
    else:
        mask = np.ones(len(X), dtype=bool)
    Xc = X.loc[mask].copy()
    neutro = np.zeros(mask.sum())
    for categoria, peso in proporcoes.items():
        Xc[variavel] = categoria
        neutro += peso * pipe.predict(Xc)
    preco[mask] = neutro
    return preco


def preco_sem_sexo(pipe, X, proporcoes, aplicar_em=("F", "M")):
    return preco_sem_variavel(pipe, X, "sexo", proporcoes, aplicar_em=list(aplicar_em))


def preco_sem_regiao(pipe, X, proporcoes):
    return preco_sem_variavel(pipe, X, "regiao", proporcoes)


def comparar_por_grupo(X, variavel, preco_com, preco_sem, y, w, extras: dict | None = None) -> pd.DataFrame:
    """Prêmio médio (ponderado pela exposição) por categoria, com e sem a variável.

    extras: {nome_coluna: previsões} — ex.: o modelo re-treinado SEM a variável.
    """
    w = np.asarray(w, float)
    cols = {"obs": np.asarray(y, float), "com": np.asarray(preco_com), "sem": np.asarray(preco_sem)}
    cols.update({k: np.asarray(v) for k, v in (extras or {}).items()})
    d = pd.DataFrame({"grupo": X[variavel].to_numpy(), "w": w, **{k: v * w for k, v in cols.items()}})
    t = d.groupby("grupo").sum()
    out = pd.DataFrame({
        "exposicao": t["w"],
        "premio_medio_observado": t["obs"] / t["w"],
        "preco_medio_com_variavel": t["com"] / t["w"],
        "preco_medio_sem_efeito_direto": t["sem"] / t["w"],
    })
    out["variacao_sem_efeito_direto_%"] = 100 * (out["preco_medio_sem_efeito_direto"] / out["preco_medio_com_variavel"] - 1)
    for k in (extras or {}):
        out[k] = t[k] / t["w"]
        out[f"variacao_{k}_%"] = 100 * (out[k] / out["preco_medio_com_variavel"] - 1)
    return out.reset_index().rename(columns={"grupo": variavel})
