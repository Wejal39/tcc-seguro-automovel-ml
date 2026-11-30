"""Métricas atuariais ponderadas pela exposição."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_gamma_deviance,
    mean_tweedie_deviance,
    r2_score,
)

import config as cfg

EPS = 1e-6


def curva_lorenz(y, pred, w=None):
    """Curva de Lorenz ordenada (Frees, Meyers & Cummings, 2011).

    Ordena as apólices pelo prêmio PREVISTO (crescente) e acumula:
      eixo x = fração da exposição;  eixo y = fração do prêmio observado (y*w).
    Empates na previsão são agregados num único ponto (segmento reto), para que
    uma previsão constante resulte exatamente em Gini = 0.
    """
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    d = pd.DataFrame({"p": pred, "w": w, "yw": y * w}).groupby("p", sort=True)[["w", "yw"]].sum()
    x = np.concatenate([[0.0], np.cumsum(d["w"].to_numpy()) / d["w"].sum()])
    L = np.concatenate([[0.0], np.cumsum(d["yw"].to_numpy()) / d["yw"].sum()])
    return x, L


def gini(y, pred, w=None) -> float:
    """Gini = 1 - 2 * área sob a curva de Lorenz (área pela regra do trapézio).

    Diagonal (modelo sem poder de ordenação) tem área 0,5 -> Gini 0.
    Quanto mais a curva fica abaixo da diagonal, maior o Gini.
    """
    x, L = curva_lorenz(y, pred, w)
    area = np.trapezoid(L, x) if hasattr(np, "trapezoid") else np.trapz(L, x)
    return float(1.0 - 2.0 * area)


def gini_normalizado(y, pred, w=None) -> float:
    """Gini do modelo dividido pelo Gini do 'oráculo' (ordenar pelo próprio y)."""
    g_max = gini(y, y, w)
    return float(gini(y, pred, w) / g_max) if g_max > 0 else np.nan


def tabela_lift(y, pred, w=None, n_faixas: int = 10) -> pd.DataFrame:
    """Lift por decil de prêmio previsto (decis de EXPOSIÇÃO, não de linhas)."""
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    ordem = np.argsort(pred, kind="mergesort")
    frac = np.cumsum(w[ordem]) / w.sum()
    decil = np.empty(len(y), dtype=int)
    decil[ordem] = np.clip(np.ceil(frac * n_faixas), 1, n_faixas).astype(int)
    df = pd.DataFrame({"decil": decil, "w": w, "yw": y * w, "pw": pred * w})
    t = df.groupby("decil").agg(exposicao=("w", "sum"), soma_obs=("yw", "sum"), soma_prev=("pw", "sum"))
    t["premio_medio_observado"] = t["soma_obs"] / t["exposicao"]
    t["premio_medio_previsto"] = t["soma_prev"] / t["exposicao"]
    media_geral = t["soma_obs"].sum() / t["exposicao"].sum()
    t["lift"] = t["premio_medio_observado"] / media_geral
    t["razao_obs_prev"] = t["premio_medio_observado"] / t["premio_medio_previsto"]
    return t.drop(columns=["soma_obs", "soma_prev"]).reset_index()


def avaliar(nome: str, y, pred, w) -> dict:
    """Bloco padrão de métricas (todas ponderadas por w = exposição)."""
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    w = np.asarray(w, float)
    n_nao_pos = int((pred <= 0).sum())
    pred_pos = np.clip(pred, EPS, None)  # deviances exigem previsão > 0
    return {
        "modelo": nome,
        "MAE_ponderado": mean_absolute_error(y, pred, sample_weight=w),
        "R2_ponderado": r2_score(y, pred, sample_weight=w),
        "deviance_gamma": mean_gamma_deviance(y, pred_pos, sample_weight=w),
        f"deviance_tweedie_p{cfg.TWEEDIE_POWER}": mean_tweedie_deviance(
            y, pred_pos, sample_weight=w, power=cfg.TWEEDIE_POWER),
        "gini": gini(y, pred, w),
        "gini_normalizado": gini_normalizado(y, pred, w),
        "razao_total_prev_obs": float((pred * w).sum() / (y * w).sum()),
        "n_previsoes_nao_positivas": n_nao_pos,
    }
