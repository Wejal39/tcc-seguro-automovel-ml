"""
Regera só as figuras SHAP (sem refazer busca, treino ou fairness).
Usa os modelos já salvos em resultados/modelos/ e a mesma amostra fixa de
5.000 linhas do teste (random_state=42). Uso: python gerar_figuras_shap.py
"""
import importlib

import joblib

import config as cfg
from nucleo.base import obter_base, tipos_colunas

m03 = importlib.import_module("03_shap_regiao_fairness")

if __name__ == "__main__":
    b = obter_base()
    Xte = b["X_teste"]
    cats, _ = tipos_colunas(b["X_treino"])
    com = joblib.load(cfg.MODELOS / "precificacao_xgb_tweedie.joblib")
    sem = joblib.load(cfg.MODELOS / "precificacao_xgb_tweedie_sem_regiao.joblib")
    amostra = Xte.sample(n=min(cfg.N_AMOSTRA_SHAP, len(Xte)), random_state=cfg.SEED)
    m03.shap_agregado(com, amostra, cats, "com regiao")
    m03.shap_agregado(sem, amostra.drop(columns="regiao"), [c for c in cats if c != "regiao"], "sem regiao")
    print("Figuras salvas em", cfg.FIGURAS)
    for f in sorted(cfg.FIGURAS.glob("shap_*.png")):
        print(" -", f.name)
