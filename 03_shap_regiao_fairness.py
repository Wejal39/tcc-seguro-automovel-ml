"""
03 — SHAP com e sem `regiao` + precificação sem efeito direto de sexo/regiao
(substitui Subscricao_Precificacao_SHAP_regiao.ipynb)

- Modelo COM regiao = XGBoost Tweedie do script 01.
- Modelo SEM regiao = mesmo procedimento (mesma amostra de tuning, mesmas
  distribuições, mesmo GroupKFold, mesma semente) e mesmo treino final.
- SHAP em amostra FIXA de 5.000 linhas do teste (random_state=42), com dummies
  agregadas por variável PRESERVANDO O SINAL (soma por linha, depois |.| e média).
  Para o objetivo Tweedie/Gamma, os valores SHAP estão na escala do log do prêmio.
- Fairness: para sexo e regiao compara (a) modelo completo, (b) preço sem efeito
  direto (média ponderada pela proporção de exposição na carteira de treino;
  sexo só entre F e M) e (c) modelo RE-TREINADO sem a variável (mesma busca).
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
from nucleo import fairness as F
from nucleo import metricas as M
from nucleo import graficos as G
from nucleo import modelos as MD
from nucleo.base import obter_base, tipos_colunas


def shap_agregado(pipe, X_amostra, cats, rotulo):
    import shap
    Xt = MD.transformar(pipe, X_amostra)
    sv = shap.TreeExplainer(pipe[-1]).shap_values(Xt)
    sv = np.asarray(sv)
    origem = [MD.variavel_de_origem(c, cats) for c in Xt.columns]
    linhas = []
    for var in dict.fromkeys(origem):
        idx = [i for i, o in enumerate(origem) if o == var]
        soma_linha = sv[:, idx].sum(axis=1)                      # preserva o sinal
        linhas.append({
            "modelo": rotulo, "variavel": var, "n_colunas": len(idx),
            "shap_medio_abs_agregado": float(np.abs(soma_linha).mean()),
            "shap_medio_abs_soma_dummies(antigo)": float(np.abs(sv[:, idx]).mean(axis=0).sum()),
        })
    tab = pd.DataFrame(linhas).sort_values("shap_medio_abs_agregado", ascending=False)
    tab["posicao"] = range(1, len(tab) + 1)

    titulo = "Modelo " + rotulo.replace("regiao", "região")
    arq = rotulo.replace(" ", "_")
    G.shap_beeswarm(sv, Xt, cats, f"SHAP por variável e categoria — {titulo}",
                    cfg.FIGURAS / f"shap_summary_{arq}.png")
    G.shap_barras_agregadas(tab, f"Importância SHAP agregada — {titulo}",
                            cfg.FIGURAS / f"shap_agregado_{arq}.png")
    return tab


def main():
    cfg.criar_pastas()
    b = obter_base()
    Xtr, Xte, ytr, yte, wtr, wte, gtr = (b[k] for k in
        ["X_treino", "X_teste", "y_treino", "y_teste", "w_treino", "w_teste", "g_treino"])
    cats, nums = tipos_colunas(Xtr)

    # ---------------- modelo COM regiao (do script 01) ----------------
    arq = cfg.MODELOS / "precificacao_xgb_tweedie.joblib"
    if not arq.exists():
        raise FileNotFoundError("Rode antes 01_precificacao.py.")
    com = joblib.load(arq)

    params_com = json.load(open(cfg.RESULTADOS / "precificacao_best_params.json", encoding="utf-8"))["xgb_best_params"]

    def modelo_sem(var):
        """XGB re-treinado SEM `var`, com o mesmo critério de busca e treino do modelo completo."""
        cats_v = [c for c in cats if c != var]
        arq_m = cfg.MODELOS / f"precificacao_xgb_tweedie_sem_{var}.joblib"
        arq_p = cfg.RESULTADOS / f"params_xgb_sem_{var}.json"
        antigo = cfg.RESULTADOS / "shap_regiao_best_params.json"  # formato da versão anterior
        if arq_p.exists() is False and var == "regiao" and antigo.exists():
            arq_p = antigo
        if arq_m.exists() and arq_p.exists() and not cfg.REFAZER_BUSCA:
            print(f"Reutilizando modelo sem {var} já treinado (TCC_REFAZER_BUSCA=1 para refazer).")
            dados_p = json.load(open(arq_p, encoding="utf-8"))
            return joblib.load(arq_m), dados_p.get(f"sem_{var}", dados_p), cats_v
        print(f"Treinando modelo sem {var} (RandomizedSearchCV + treino final) ...")
        Xs = Xtr.drop(columns=var)
        idx = MD.amostra_tuning(len(Xtr))
        busca = MD.buscar(MD.pipeline_xgb(cats_v, nums), MD.DIST_XGB,
                          Xs.iloc[idx], ytr.iloc[idx], wtr.iloc[idx], gtr.iloc[idx])
        params = MD.params_limpos(busca.best_params_)
        modelo = MD.pipeline_xgb(cats_v, nums, **params).fit(Xs, ytr, sample_weight=wtr)
        joblib.dump(modelo, arq_m)
        MD.salvar_json(params, cfg.RESULTADOS / f"params_xgb_sem_{var}.json")
        return modelo, params, cats_v

    sem, params_sem, cats_sem = modelo_sem("regiao")
    sem_sexo, params_sem_sexo, _ = modelo_sem("sexo")
    MD.salvar_json({"com_todas": params_com, "sem_regiao": params_sem, "sem_sexo": params_sem_sexo},
                   cfg.RESULTADOS / "shap_regiao_best_params.json")

    p_com = com.predict(Xte)
    p_sem = sem.predict(Xte.drop(columns="regiao"))
    p_sem_sexo = sem_sexo.predict(Xte.drop(columns="sexo"))
    comp = pd.DataFrame([M.avaliar("XGB com regiao", yte, p_com, wte),
                         M.avaliar("XGB sem regiao", yte, p_sem, wte)])
    comp.to_csv(cfg.RESULTADOS / "shap_regiao_comparacao_metricas.csv", index=False)
    print(comp.to_string(index=False))

    # ---------------- SHAP (amostra fixa do teste) ----------------
    amostra = Xte.sample(n=min(cfg.N_AMOSTRA_SHAP, len(Xte)), random_state=cfg.SEED)
    t1 = shap_agregado(com, amostra, cats, "com regiao")
    t2 = shap_agregado(sem, amostra.drop(columns="regiao"), cats_sem, "sem regiao")
    shap_tab = pd.concat([t1, t2])
    shap_tab.to_csv(cfg.RESULTADOS / "shap_importancia_agregada.csv", index=False)
    print(shap_tab.to_string(index=False))

    # ---------------- Fairness ----------------
    # Para cada variável: (a) modelo completo, (b) preço sem efeito direto
    # (neutralização), (c) modelo re-treinado SEM a variável.
    # sexo: neutraliza só entre F e M (pessoa física). 'J' (pessoa jurídica) e
    # outros códigos não são gênero e mantêm o preço do modelo.
    linhas = []
    for var, aplicar_em, p_retreino in [("sexo", ["F", "M"], p_sem_sexo), ("regiao", None, p_sem)]:
        prop = F.proporcoes_carteira(Xtr, wtr, var)
        p_neutro = F.preco_sem_variavel(com, Xte, var, prop, aplicar_em=aplicar_em)
        for nome, p in [(f"XGB completo — preço sem efeito direto de {var}", p_neutro),
                        (f"XGB re-treinado sem {var}", p_retreino)]:
            r = M.avaliar(nome, yte, p, wte)
            r["variacao_media_abs_preco_%"] = float(100 * np.average(np.abs(p / p_com - 1), weights=wte))
            linhas.append(r)
        g = F.comparar_por_grupo(Xte, var, p_com, p_neutro, yte, wte,
                                 extras={"preco_medio_modelo_sem_variavel": p_retreino})
        g.to_csv(cfg.RESULTADOS / f"fairness_por_grupo_{var}.csv", index=False)
        print(f"\nPrêmio médio por {var}:")
        print(g.round(2).to_string(index=False))
        prop.rename("proporcao_exposicao_treino").to_csv(cfg.RESULTADOS / f"fairness_proporcoes_{var}.csv")
    base_linha = comp.iloc[[0]].assign(modelo="XGB completo (com todas as variáveis)")
    fair = pd.concat([base_linha, pd.DataFrame(linhas)], ignore_index=True)
    fair.to_csv(cfg.RESULTADOS / "fairness_metricas.csv", index=False)
    print(fair.to_string(index=False))

if __name__ == "__main__":
    main()
