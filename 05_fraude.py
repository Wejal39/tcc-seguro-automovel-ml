"""
05 — Detecção de fraude em sinistros (substitui Sinistros_Fraude_CORRIGIDO - Seguros.ipynb)

Mudanças principais:
- EDA de sinistros_fatais.csv REMOVIDA do fluxo de modelagem (base diferente,
  não alimenta o modelo).
- Pré-processamento dentro do Pipeline (ajustado só no treino).
- XGBoost regularizado (max_depth 3–4, min_child_weight 5–10, reg_lambda) com
  early stopping numa VALIDAÇÃO separada do treino; o teste só é tocado no fim.
- StratifiedKFold(n_splits=5, shuffle=True, random_state=42) para CV e para as
  probabilidades fora-da-amostra (OOF) usadas na escolha do limiar.
- Limiar escolhido por CUSTO: custo = custo_auditoria*(VP+FP) + custo_fp_extra*FP + valor_medio_sinistro*FN,
  em unidades monetárias, com custos como fração do sinistro médio + análise de sensibilidade.
"""
from __future__ import annotations

import itertools

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as cfg
from nucleo import dados
from nucleo.modelos import salvar_json

MIN_ARVORES = 20
GRADE_XGB = {"max_depth": [3, 4], "min_child_weight": [5, 10], "reg_lambda": [1, 5, 10]}


def prep(cats, nums, escalar=False):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("esc", StandardScaler())] if escalar else [])
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="NA")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats),
        ("num", Pipeline(num), nums),
    ], verbose_feature_names_out=False)


def xgb_clf(scale, **p):
    from xgboost import XGBClassifier
    return XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=scale, eval_metric="auc", tree_method="hist",
                         random_state=cfg.SEED, n_jobs=-1, **p)


def custo(y, prob, t, valor_medio, custo_aud, custo_fp=0.0):
    """custo = custo_auditoria*(VP+FP) + custo_fp_extra*FP + valor_medio_sinistro*FN"""
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return custo_aud * (tp + fp) + custo_fp * fp + valor_medio * fn, tp, fp, fn, tn


def curva_custo(y, prob, valor_medio, custo_aud, custo_fp=0.0):
    linhas = []
    for t in np.round(np.arange(0.01, 1.00, 0.01), 2):
        c, tp, fp, fn, tn = custo(y, prob, t, valor_medio, custo_aud, custo_fp)
        linhas.append({"limiar": t, "custo_total": c, "VP": tp, "FP": fp, "FN": fn, "VN": tn})
    return pd.DataFrame(linhas)


def main():
    cfg.criar_pastas()
    X, y, valores = dados.carregar_fraude()
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    nums = [c for c in X.columns if c not in cats]
    # colunas de texto podem misturar números e strings (ex.: códigos lidos do Excel);
    # o OneHotEncoder exige tipo uniforme -> tudo vira string, ausentes viram "NA"
    for c in cats:
        X[c] = X[c].where(X[c].notna(), "NA").astype(str)
    salvar_json({"categoricas": cats, "numericas": nums, "colunas_X": list(X.columns)},
                cfg.RESULTADOS / "fraude_colunas_X.json")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=cfg.SEED)
    scale = float((ytr == 0).sum() / (ytr == 1).sum())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.SEED)

    # ---------- XGBoost: grade pequena + early stopping em validação separada ----------
    # Com só 800 linhas de treino, uma única validação de 160 linhas é muito ruidosa
    # (na 1ª execução o early stopping parou em 2 árvores). Por isso o early stopping
    # é feito em CADA dobra do StratifiedKFold(5) do treino: a dobra de validação
    # nunca é o teste. Escolhe-se a combinação com maior AUC média, e n_estimators
    # = mediana das melhores iterações (com mínimo de MIN_ARVORES).
    busca = []
    for md, mcw, lam in itertools.product(*GRADE_XGB.values()):
        aucs, iters = [], []
        for i_a, i_v in skf.split(Xtr, ytr):
            Xa, Xv, ya, yv = Xtr.iloc[i_a], Xtr.iloc[i_v], ytr.iloc[i_a], ytr.iloc[i_v]
            p_es = prep(cats, nums).fit(Xa)
            m = xgb_clf(scale, n_estimators=2000, max_depth=md, min_child_weight=mcw,
                        reg_lambda=lam, early_stopping_rounds=100)
            m.fit(p_es.transform(Xa), ya, eval_set=[(p_es.transform(Xv), yv)], verbose=False)
            iters.append(int(m.best_iteration) + 1)
            aucs.append(roc_auc_score(yv, m.predict_proba(p_es.transform(Xv))[:, 1]))
        busca.append({"max_depth": md, "min_child_weight": mcw, "reg_lambda": lam,
                      "auc_validacao_media": float(np.mean(aucs)), "auc_validacao_dp": float(np.std(aucs)),
                      "melhores_iteracoes": iters, "n_estimators_mediana": int(np.median(iters))})
    busca = pd.DataFrame(busca).sort_values("auc_validacao_media", ascending=False)
    busca.to_csv(cfg.RESULTADOS / "fraude_xgb_busca_validacao.csv", index=False)
    melhor = busca.iloc[0]
    xgb_params = {"max_depth": int(melhor.max_depth), "min_child_weight": int(melhor.min_child_weight),
                  "reg_lambda": float(melhor.reg_lambda),
                  "n_estimators": max(int(melhor.n_estimators_mediana), MIN_ARVORES)}
    print("XGB escolhido:", xgb_params)

    modelos = {
        "Regressao Logistica": Pipeline([("prep", prep(cats, nums, escalar=True)),
            ("m", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=cfg.SEED))]),
        "Random Forest": Pipeline([("prep", prep(cats, nums)),
            ("m", RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                         class_weight="balanced", n_jobs=-1, random_state=cfg.SEED))]),
        "XGBoost regularizado": Pipeline([("prep", prep(cats, nums)), ("m", xgb_clf(scale, **xgb_params))]),
    }

    valor_medio = cfg.VALOR_MEDIO_SINISTRO or float(valores.loc[ytr[ytr == 1].index].mean())
    custo_aud = cfg.CUSTO_AUDITORIA_FRAC * valor_medio
    custo_fp = cfg.CUSTO_FP_FRAC * valor_medio
    print(f"Valores em unidades monetárias (u.m.): valor_medio_sinistro V = {valor_medio:,.2f} | "
          f"custo_auditoria = {cfg.CUSTO_AUDITORIA_FRAC:.0%} de V = {custo_aud:,.2f} | "
          f"custo_fp_extra = {cfg.CUSTO_FP_FRAC:.0%} de V = {custo_fp:,.2f}")
    # Com probabilidades calibradas, auditar compensa quando p*V > C_aud + (1-p)*C_fp,
    # ou seja, p* = (C_aud + C_fp) / (V + C_fp). Os modelos usam pesos de classe
    # (probabilidades não calibradas), por isso o limiar usado é o empírico (OOF).
    t_teorico = (custo_aud + custo_fp) / (valor_medio + custo_fp)
    print(f"Limiar teórico (probabilidade calibrada): {t_teorico:.4f}")

    linhas, curvas, probs_teste, oofs = [], [], {}, {}
    for nome, pipe in modelos.items():
        oof = cross_val_predict(pipe, Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
        auc_folds = [roc_auc_score(ytr.iloc[te], oof[te]) for _, te in skf.split(Xtr, ytr)]
        oofs[nome] = oof
        cc = curva_custo(ytr.to_numpy(), oof, valor_medio, custo_aud, custo_fp)
        t_otimo = float(cc.loc[cc["custo_total"].idxmin(), "limiar"])
        cc.insert(0, "modelo", nome)
        curvas.append(cc)

        pipe.fit(Xtr, ytr)
        p_te = pipe.predict_proba(Xte)[:, 1]
        p_tr = pipe.predict_proba(Xtr)[:, 1]
        probs_teste[nome] = p_te
        for rotulo, t in [("limiar_custo_otimo(OOF)", t_otimo), ("limiar_0.5", 0.5)]:
            pred = (p_te >= t).astype(int)
            c, tp, fp, fn, tn = custo(yte.to_numpy(), p_te, t, valor_medio, custo_aud, custo_fp)
            linhas.append({
                "modelo": nome, "criterio_limiar": rotulo, "limiar": t,
                "AUC_CV5_media": np.mean(auc_folds), "AUC_CV5_dp": np.std(auc_folds),
                "AUC_treino": roc_auc_score(ytr, p_tr), "AUC_teste": roc_auc_score(yte, p_te),
                "PR_AUC_teste": average_precision_score(yte, p_te),
                "Recall": recall_score(yte, pred), "Precision": precision_score(yte, pred, zero_division=0),
                "F1": f1_score(yte, pred, zero_division=0), "VP": tp, "FP": fp, "FN": fn, "VN": tn,
                "custo_teste": c, "custo_sem_modelo(teste)": valor_medio * int(yte.sum()),
                "economia_estimada_teste": valor_medio * int(yte.sum()) - c,
                "reducao_custo_%": 100 * (1 - c / (valor_medio * int(yte.sum()))),
            })
        joblib.dump(pipe, cfg.MODELOS / f"fraude_{nome.split()[0].lower()}.joblib")

    tab = pd.DataFrame(linhas)
    tab.to_csv(cfg.RESULTADOS / "fraude_metricas.csv", index=False)

    # ---------- Análise de sensibilidade aos custos (limiar sempre escolhido no OOF) ----------
    sens = []
    yt, yv = ytr.to_numpy(), yte.to_numpy()
    base_sem_modelo = valor_medio * int(yv.sum())
    for fa, ff in itertools.product(cfg.SENSIB_AUDITORIA_FRAC, cfg.SENSIB_FP_FRAC):
        ca, cf = fa * valor_medio, ff * valor_medio
        for nome in modelos:
            cc = curva_custo(yt, oofs[nome], valor_medio, ca, cf)
            t = float(cc.loc[cc["custo_total"].idxmin(), "limiar"])
            c, tp, fp, fn, tn = custo(yv, probs_teste[nome], t, valor_medio, ca, cf)
            sens.append({"custo_auditoria_%V": 100 * fa, "custo_fp_extra_%V": 100 * ff, "modelo": nome,
                         "limiar_OOF": t, "auditados_%": 100 * (tp + fp) / len(yv),
                         "Recall": tp / max(tp + fn, 1), "Precision": tp / max(tp + fp, 1),
                         "custo_teste_um": c, "reducao_custo_%": 100 * (1 - c / base_sem_modelo)})
    sens = pd.DataFrame(sens)
    sens.to_csv(cfg.RESULTADOS / "fraude_sensibilidade_custos.csv", index=False)
    print("\nSensibilidade (XGBoost):")
    print(sens[sens.modelo == "XGBoost regularizado"].round(3).to_string(index=False))
    venc = sens.loc[sens.groupby(["custo_auditoria_%V", "custo_fp_extra_%V"])["custo_teste_um"].idxmin(), "modelo"]
    print("Modelo de menor custo por cenário:", venc.value_counts().to_dict())
    pd.concat(curvas).to_csv(cfg.RESULTADOS / "fraude_curva_custo_limiar_OOF.csv", index=False)
    pd.DataFrame({"y": yte.to_numpy(), "prob_xgb": probs_teste["XGBoost regularizado"]}) \
        .to_csv(cfg.RESULTADOS / "fraude_probabilidades_teste.csv", index=False)
    salvar_json({"xgb": xgb_params, "grade": GRADE_XGB, "valor_medio_sinistro": valor_medio,
                 "custo_auditoria": custo_aud, "custo_auditoria_frac_V": cfg.CUSTO_AUDITORIA_FRAC,
                 "custo_fp_extra": custo_fp, "custo_fp_frac_V": cfg.CUSTO_FP_FRAC,
                 "unidade": "unidades monetarias (estudo de caso didatico)", "limiar_teorico": t_teorico}, cfg.RESULTADOS / "fraude_best_params.json")
    print(tab.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 6))
    for nome, p in probs_teste.items():
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, label=f"{nome} (AUC={roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Recall")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "fraude_roc.png", dpi=150)


if __name__ == "__main__":
    main()
