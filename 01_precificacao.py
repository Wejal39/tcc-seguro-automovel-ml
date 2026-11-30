"""
01 — Precificação (substitui Subscricao_Precificacao_CORRIGIDO*.ipynb, seções 0–15)

Alvo:  y = premio_medio = premio1 / exposicao1     Peso: w = exposicao1
X:     só variáveis conhecidas na cotação (categoria, regiao, idade_ord,
       idade_nao_inf, sexo, ano_modelo, is_media). SEM freq_sin*/indeniz*,
       premio1, exposicao1, cod_modelo e envio.
Split: GroupShuffleSplit por cod_modelo (ou temporal por envio, ver config).
Modelos: Regressão Linear, Random Forest e XGBoost Tweedie, todos com sample_weight.
"""
from __future__ import annotations

import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as cfg
from nucleo import metricas as M
from nucleo import modelos as MD
from nucleo.base import obter_base, tipos_colunas


def main():
    cfg.criar_pastas()
    b = obter_base()
    Xtr, Xte, ytr, yte, wtr, wte, gtr = (b[k] for k in
        ["X_treino", "X_teste", "y_treino", "y_teste", "w_treino", "w_teste", "g_treino"])
    cats, nums = tipos_colunas(Xtr)
    MD.salvar_json({"categoricas": cats, "numericas": nums, "colunas_X": list(Xtr.columns)},
                   cfg.RESULTADOS / "precificacao_colunas_X.json")

    resultados, previsoes, tempos = [], {}, {}

    # ---------------- Regressão Linear (baseline) ----------------
    t = time.time()
    lr = MD.pipeline_lr(cats, nums).fit(Xtr, ytr, sample_weight=wtr)
    tempos["Regressao Linear"] = time.time() - t
    previsoes["Regressao Linear"] = lr.predict(Xte)

    # ---------------- Random Forest ----------------
    rf_params = dict(cfg.RF_PARAMS)
    if cfg.TUNAR_RF:
        idx = MD.amostra_tuning(len(Xtr))
        busca_rf = MD.buscar(MD.pipeline_rf(cats, nums), MD.DIST_RF,
                             Xtr.iloc[idx], ytr.iloc[idx], wtr.iloc[idx], gtr.iloc[idx])
        rf_params = MD.params_limpos(busca_rf.best_params_)
    t = time.time()
    rf = MD.pipeline_rf(cats, nums, **rf_params).fit(Xtr, ytr, sample_weight=wtr)
    tempos["Random Forest"] = time.time() - t
    previsoes["Random Forest"] = rf.predict(Xte)

    # ---------------- XGBoost Tweedie: busca em amostra -> treino final completo ----------------
    idx = MD.amostra_tuning(len(Xtr))
    print(f"RandomizedSearchCV do XGBoost em {len(idx):,} linhas do treino ...")
    busca = MD.buscar(MD.pipeline_xgb(cats, nums), MD.DIST_XGB,
                      Xtr.iloc[idx], ytr.iloc[idx], wtr.iloc[idx], gtr.iloc[idx])
    xgb_params = MD.params_limpos(busca.best_params_)
    pd.DataFrame(busca.cv_results_).to_csv(cfg.RESULTADOS / "precificacao_xgb_busca_cv.csv", index=False)
    t = time.time()
    xgb = MD.pipeline_xgb(cats, nums, **xgb_params).fit(Xtr, ytr, sample_weight=wtr)
    tempos["XGBoost Tweedie"] = time.time() - t
    previsoes["XGBoost Tweedie"] = xgb.predict(Xte)

    MD.salvar_json({
        "xgb_best_params": xgb_params,
        "xgb_objetivo": cfg.XGB_OBJETIVO,
        "tweedie_variance_power": cfg.TWEEDIE_POWER,
        "xgb_melhor_mae_cv_ponderado": float(-busca.best_score_),
        "n_amostra_tuning": int(len(idx)),
        "rf_params": rf_params,
        "rf_params_origem": "RandomizedSearchCV" if cfg.TUNAR_RF else "GridSearch de 2026-09-13 (fixo)",
        "split": cfg.ESTRATEGIA_SPLIT,
    }, cfg.RESULTADOS / "precificacao_best_params.json")

    # ---------------- Métricas (teste, ponderadas pela exposição) ----------------
    lifts = []
    for nome, p in previsoes.items():
        r = M.avaliar(nome, yte, p, wte)
        r["tempo_treino_s"] = round(tempos[nome], 1)
        resultados.append(r)
        lt = M.tabela_lift(yte, p, wte)
        lt.insert(0, "modelo", nome)
        lifts.append(lt)

    # overfitting: mesma métrica no treino (amostra para não estourar memória/tempo)
    idx_o = MD.amostra_tuning(len(Xtr), 300_000)
    for r, modelo in zip(resultados, [lr, rf, xgb]):
        r["MAE_ponderado_treino"] = M.mean_absolute_error(
            ytr.iloc[idx_o], modelo.predict(Xtr.iloc[idx_o]), sample_weight=wtr.iloc[idx_o])

    tab = pd.DataFrame(resultados)
    tab.to_csv(cfg.RESULTADOS / "precificacao_metricas.csv", index=False)
    pd.concat(lifts).to_csv(cfg.RESULTADOS / "precificacao_lift_decis.csv", index=False)
    print(tab.to_string(index=False))

    # previsões do teste (para o GLM e para auditoria)
    pd.DataFrame({"y": yte, "w": wte, **{k: v for k, v in previsoes.items()}}) \
        .to_pickle(cfg.RESULTADOS / "cache" / "previsoes_teste_precificacao.pkl")

    # ---------------- Gráficos ----------------
    fig, ax = plt.subplots(figsize=(6, 6))
    for nome, p in previsoes.items():
        x, L = M.curva_lorenz(yte, p, wte)
        ax.plot(x, L, label=f"{nome} (Gini norm.={M.gini_normalizado(yte, p, wte):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Fração acumulada da exposição (ordenada pelo prêmio previsto)")
    ax.set_ylabel("Fração acumulada do prêmio observado")
    ax.set_title("Curva de Lorenz ordenada — teste")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "precificacao_lorenz.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    lt = pd.concat(lifts)
    for nome, g in lt.groupby("modelo"):
        ax.plot(g["decil"], g["lift"], marker="o", label=nome)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("Decil de prêmio previsto")
    ax.set_ylabel("Lift (observado / média)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "precificacao_lift.png", dpi=150)

    imp = pd.Series(xgb[-1].feature_importances_, index=MD.nomes_features(xgb)).sort_values(ascending=False)
    imp.rename("importancia_gain").to_csv(cfg.RESULTADOS / "precificacao_importancia_xgb.csv")

    joblib.dump(xgb, cfg.MODELOS / "precificacao_xgb_tweedie.joblib")
    joblib.dump(rf, cfg.MODELOS / "precificacao_rf.joblib")
    joblib.dump(lr, cfg.MODELOS / "precificacao_lr.joblib")
    print("OK — resultados em", cfg.RESULTADOS)


if __name__ == "__main__":
    main()
