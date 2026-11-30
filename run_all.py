"""
Execução única de todo o fluxo, na ordem certa:
  01 precificação -> 05 fraude -> 02 retroalimentação (demo) -> 03 SHAP/fairness -> 04 GLM Gamma
Uso:  python run_all.py            (tudo)
      python run_all.py 01 04      (só as etapas indicadas)
"""
import importlib
import sys
import time

ETAPAS = {
    "01": "01_precificacao",
    "05": "05_fraude",
    "02": "02_retroalimentacao_demo",
    "03": "03_shap_regiao_fairness",
    "04": "04_glm_gamma",
}

if __name__ == "__main__":
    escolhidas = sys.argv[1:] or list(ETAPAS)
    for k in ETAPAS:
        if k not in escolhidas:
            continue
        print(f"\n{'=' * 78}\n>>> {ETAPAS[k]}\n{'=' * 78}")
        t = time.time()
        importlib.import_module(ETAPAS[k]).main()
        print(f"<<< {ETAPAS[k]} concluído em {time.time() - t:,.0f}s")
