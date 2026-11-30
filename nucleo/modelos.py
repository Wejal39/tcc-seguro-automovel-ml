"""Pipelines de precificação (imputação dentro do Pipeline) e busca de hiperparâmetros.

Usa o *metadata routing* do scikit-learn (>= 1.4) para que `sample_weight`
(= exposição) chegue ao fit do modelo E ao scorer dentro do RandomizedSearchCV.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config as cfg

sklearn.set_config(enable_metadata_routing=True)


def preprocessador(categoricas, numericas, drop_first: bool = False) -> ColumnTransformer:
    """One-hot nas categóricas + imputação pela mediana nas numéricas.

    Tudo é ajustado SÓ no treino quando o Pipeline recebe .fit(X_treino).
    drop_first=True é usado no GLM (identificabilidade com intercepto).
    """
    ohe = OneHotEncoder(
        handle_unknown="ignore",
        drop="first" if drop_first else None,
        sparse_output=False,
        dtype=np.float32,
    )
    return ColumnTransformer(
        [("cat", ohe, list(categoricas)),
         ("num", SimpleImputer(strategy="median"), list(numericas))],
        verbose_feature_names_out=False,
    )


def _com_peso(est):
    return est.set_fit_request(sample_weight=True)


def xgb_regressor(**params):
    from xgboost import XGBRegressor
    base = dict(
        objective=cfg.XGB_OBJETIVO,
        tree_method="hist",
        n_jobs=-1,
        random_state=cfg.SEED,
    )
    if cfg.XGB_OBJETIVO == "reg:tweedie":
        base["tweedie_variance_power"] = cfg.TWEEDIE_POWER
    base.update(params)
    return _com_peso(XGBRegressor(**base))


def pipeline(modelo, categoricas, numericas) -> Pipeline:
    return Pipeline([("prep", preprocessador(categoricas, numericas)), ("modelo", modelo)])


def pipeline_lr(cats, nums):
    return pipeline(_com_peso(LinearRegression()), cats, nums)


def pipeline_rf(cats, nums, **params):
    p = {**cfg.RF_PARAMS, **params}
    return pipeline(_com_peso(RandomForestRegressor(n_jobs=-1, random_state=cfg.SEED, **p)), cats, nums)


def pipeline_xgb(cats, nums, **params):
    return pipeline(xgb_regressor(**params), cats, nums)


DIST_XGB = {
    "modelo__n_estimators": randint(300, 1001),
    "modelo__learning_rate": uniform(0.02, 0.10),      # 0.02–0.12
    "modelo__max_depth": randint(3, 9),
    "modelo__min_child_weight": [1, 5, 10, 50, 100],
    "modelo__subsample": uniform(0.6, 0.4),
    "modelo__colsample_bytree": uniform(0.6, 0.4),
    "modelo__reg_lambda": [0.5, 1, 5, 10, 20],
}

DIST_RF = {
    "modelo__n_estimators": [50, 100],
    "modelo__max_depth": [8, 12, 16],
    "modelo__min_samples_split": [2, 5, 20],
    "modelo__min_samples_leaf": [1, 5, 20],
}


def scorer_mae_ponderado():
    """Equivalente a scoring='neg_mean_absolute_error', mas ponderado pela exposição."""
    return make_scorer(mean_absolute_error, greater_is_better=False).set_score_request(sample_weight=True)


def amostra_tuning(n_total: int, n: int | None = None) -> np.ndarray:
    n = min(n or cfg.N_AMOSTRA_TUNING, n_total)
    rng = np.random.default_rng(cfg.SEED)
    return np.sort(rng.choice(n_total, size=n, replace=False))


def buscar(pipe, distribuicoes, X, y, w, grupos, n_iter=None, n_jobs=1) -> RandomizedSearchCV:
    """RandomizedSearchCV com GroupKFold(3) por cod_modelo e MAE ponderado."""
    busca = RandomizedSearchCV(
        pipe,
        distribuicoes,
        n_iter=n_iter or cfg.N_ITER_TUNING,
        scoring=scorer_mae_ponderado(),
        cv=GroupKFold(n_splits=cfg.N_SPLITS_TUNING),
        random_state=cfg.SEED,
        n_jobs=n_jobs,
        refit=False,
        verbose=1,
    )
    busca.fit(X, y, sample_weight=w, groups=grupos)
    print("Melhores parâmetros:", busca.best_params_)
    print("Melhor MAE ponderado (CV):", -busca.best_score_)
    return busca


def params_limpos(best_params: dict) -> dict:
    """Remove o prefixo 'modelo__' e converte tipos numpy para JSON."""
    out = {}
    for k, v in best_params.items():
        k = k.replace("modelo__", "")
        out[k] = v.item() if hasattr(v, "item") else v
    return out


def salvar_json(obj, caminho) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def nomes_features(pipe: Pipeline) -> list[str]:
    return list(pipe[:-1].get_feature_names_out())


def variavel_de_origem(nome_feature: str, categoricas) -> str:
    for c in categoricas:
        if nome_feature.startswith(c + "_"):
            return c
    return nome_feature


def transformar(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(pipe[:-1].transform(X), columns=nomes_features(pipe), index=X.index)
