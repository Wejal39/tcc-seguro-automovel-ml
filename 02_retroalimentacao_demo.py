"""
02 — Loop de retroalimentação Fraude -> Precificação  (DEMONSTRAÇÃO CONCEITUAL)

Substitui as seções 16–19 de Subscricao_Precificacao_CORRIGIDO_Seguros_v2_retroalimentacao.ipynb.

POR QUE É SÓ DEMONSTRAÇÃO
- AUTOSEG e a planilha de fraude NÃO têm chave comum de segurado/apólice.
- A versão anterior ligava o score aos segurados por decis de freq_sin1..4/9
  (sinistros do MESMO período = vazamento), o que fazia o score carregar
  informação do alvo e podia inflar métricas.
- Aqui o score é sorteado da distribuição empírica de probabilidades do modelo
  de fraude (script 05), SEM usar nenhuma coluna do AUTOSEG. Logo, por
  construção, ele não carrega sinal real: o objetivo é só provar que o
  encanamento Módulo II -> feature -> Módulo I funciona.
- O resultado vai para um arquivo separado e NUNCA entra na tabela principal
  de comparação de modelos (precificacao_metricas.csv).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from nucleo import metricas as M
from nucleo import modelos as MD
from nucleo.base import obter_base, tipos_colunas


def main():
    arq_probs = cfg.RESULTADOS / "fraude_probabilidades_teste.csv"
    arq_params = cfg.RESULTADOS / "precificacao_best_params.json"
    if not arq_probs.exists() or not arq_params.exists():
        raise FileNotFoundError("Rode antes 01_precificacao.py e 05_fraude.py.")

    import json
    xgb_params = json.load(open(arq_params, encoding="utf-8"))["xgb_best_params"]
    probs = pd.read_csv(arq_probs)["prob_xgb"].to_numpy()

    b = obter_base()
    Xtr, Xte, ytr, yte, wtr, wte = (b[k] for k in
        ["X_treino", "X_teste", "y_treino", "y_teste", "w_treino", "w_teste"])
    cats, nums = tipos_colunas(Xtr)

    rng = np.random.default_rng(cfg.SEED)
    Xtr2, Xte2 = Xtr.copy(), Xte.copy()
    Xtr2["score_risco_fraude_simulado"] = rng.choice(probs, size=len(Xtr2), replace=True)
    Xte2["score_risco_fraude_simulado"] = rng.choice(probs, size=len(Xte2), replace=True)

    linhas = []
    for nome, a, t, n in [("XGB sem score", Xtr, Xte, nums),
                          ("XGB com score simulado", Xtr2, Xte2, nums + ["score_risco_fraude_simulado"])]:
        pipe = MD.pipeline_xgb(cats, n, **xgb_params).fit(a, ytr, sample_weight=wtr)
        r = M.avaliar(nome, yte, pipe.predict(t), wte)
        r["natureza"] = "DEMONSTRACAO_CONCEITUAL - nao reportar como ganho preditivo"
        linhas.append(r)

    tab = pd.DataFrame(linhas)
    tab.to_csv(cfg.RESULTADOS / "retroalimentacao_DEMONSTRACAO.csv", index=False)
    print(tab.to_string(index=False))
    print("\nDiferenças devem ficar próximas de zero: o score simulado é independente do alvo.")


if __name__ == "__main__":
    main()
