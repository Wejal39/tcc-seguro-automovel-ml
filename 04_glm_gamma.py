"""
04 — GLM Gamma com link log (substitui GLM_Gamma_isolado.ipynb)

Mesmo alvo, peso e split dos scripts 01–03. Duas formulações equivalentes:
  (a) var_weights: y = premio_medio, var_weights = exposicao1
  (b) offset:      y = premio1,      offset = log(exposicao1)  -> taxa = previsão / exposição
      ATENÇÃO: (b) NÃO é equivalente a (a). Sem var_weights, cada apólice pesa igual,
      não importa a exposição (Var(Y) = φ·μ²). Com offset E var_weights=exposição, o
      resultado seria idêntico ao de (a), porque a deviance Gamma não muda com a escala.
      (b) é mantido só como análise de sensibilidade; o modelo alinhado é (a).
Sem cortes de prêmio < R$1 nem teto nas previsões: as linhas inválidas já foram
removidas pelo filtro premio1>0 e exposicao1>0, e previsões extremas são apenas
CONTADAS e reportadas (não alteradas).
Ajuste: IRLS próprio em blocos (nucleo/glm.py); o IRLS do statsmodels deu
MemoryError na base completa. Mesmo estimador de máxima verossimilhança.
Pré-processamento (ajustado só no treino): one-hot com drop='first',
mediana para NaN, log1p(is_media) — no link log isso estima uma elasticidade em
vez de um efeito linear de uma variável de cauda pesada — e padronização.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config as cfg
from nucleo import metricas as M
from nucleo.base import obter_base, tipos_colunas
from nucleo.glm import GLMGammaLog


def desenho(cats, nums):
    num_log = [c for c in nums if c == "is_media"]
    num_lin = [c for c in nums if c != "is_media"]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cats),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num_lin),
        ("log", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("esc", StandardScaler())]), num_log),
    ], verbose_feature_names_out=False)


def main():
    cfg.criar_pastas()
    b = obter_base()
    Xtr, Xte, ytr, yte, wtr, wte = (b[k] for k in
        ["X_treino", "X_teste", "y_treino", "y_teste", "w_treino", "w_teste"])
    cats, nums = tipos_colunas(Xtr)

    prep = desenho(cats, nums).fit(Xtr)
    cols = ["const"] + list(prep.get_feature_names_out())
    # matriz de desenho em float32 (metade da memória); cada bloco vira float64 no IRLS
    Dtr = np.hstack([np.ones((len(Xtr), 1), np.float32), prep.transform(Xtr).astype(np.float32)])
    Dte = np.hstack([np.ones((len(Xte), 1), np.float32), prep.transform(Xte).astype(np.float32)])
    # remove colunas constantes no treino (ex.: categoria rara ausente no treino)
    manter = [0] + [j for j in range(1, Dtr.shape[1]) if Dtr[:, j].std() > 0]
    removidas = [cols[j] for j in range(len(cols)) if j not in manter]
    if removidas:
        print("Colunas constantes removidas:", removidas)
    Dtr, Dte, cols = Dtr[:, manter], Dte[:, manter], [cols[j] for j in manter]
    print(f"Matriz de desenho: {Dtr.shape[0]:,} x {Dtr.shape[1]} ({Dtr.nbytes / 1e9:.2f} GB)")

    linhas, coefs, lifts = [], [], []
    formulacoes = {
        "GLM Gamma (var_weights)": dict(y=ytr.to_numpy(), kw={"var_weights": wtr.to_numpy()}),
        "GLM Gamma (offset, sem var_weights - sensibilidade)": dict(
            y=b["premio_treino"].to_numpy(), kw={"offset": np.log(wtr.to_numpy())}),
    }
    for nome, f in formulacoes.items():
        print(f"\n{nome}")
        t = time.time()
        res = GLMGammaLog().fit(Dtr, f["y"], nomes=cols, **f["kw"])
        seg = time.time() - t
        pred = res.predict(Dte)  # sem offset = taxa por unidade de exposição nos dois casos
        r = M.avaliar(nome, yte, pred, wte)
        r.update({
            "metodo_ajuste": "IRLS em blocos (equações normais)", "iteracoes": res.n_iter_,
            "convergiu": res.convergiu_, "tempo_s": round(seg, 1),
            "deviance_treino": res.deviance_, "null_deviance_treino": res.null_deviance_,
            "pseudo_R2_deviance_treino": 1 - res.deviance_ / res.null_deviance_,
            "escala_phi": res.escala_, "aic": res.aic_,
            "n_prev_acima_max_y_treino": int((pred > ytr.max()).sum()),
        })
        linhas.append(r)
        coefs.append(pd.DataFrame({"modelo": nome, "variavel": cols, "coef": res.params_,
                                   "erro_padrao": res.bse_, "p_valor": res.pvalues_,
                                   "exp_coef": np.exp(res.params_)}))
        lt = M.tabela_lift(yte, pred, wte)
        lt.insert(0, "modelo", nome)
        lifts.append(lt)
        print(nome, "->", {k: round(r[k], 4) for k in ("MAE_ponderado", "deviance_gamma", "gini_normalizado")})

    pd.DataFrame(linhas).to_csv(cfg.RESULTADOS / "glm_gamma_metricas.csv", index=False)
    pd.concat(coefs).to_csv(cfg.RESULTADOS / "glm_gamma_coeficientes.csv", index=False)
    pd.concat(lifts).to_csv(cfg.RESULTADOS / "glm_gamma_lift_decis.csv", index=False)
    print(pd.DataFrame(linhas).to_string(index=False))


if __name__ == "__main__":
    main()
