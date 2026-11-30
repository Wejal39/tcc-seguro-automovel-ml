"""Gráficos SHAP em português, sem cortes de rótulo."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))

ROTULOS_VAR = {
    "is_media": "importância segurada média",
    "ano_modelo": "ano do modelo",
    "idade_ord": "faixa etária (ordinal)",
    "idade_nao_inf": "idade não informada",
    "categoria_veiculo": "categoria do veículo",
    "regiao": "região",
    "sexo": "sexo",
}


def nome_legivel(coluna: str, categoricas) -> str:
    for c in categoricas:
        if coluna.startswith(c + "_"):
            return f"{ROTULOS_VAR.get(c, c)}: {coluna[len(c) + 1:]}"
    return ROTULOS_VAR.get(coluna, coluna)


def shap_beeswarm(sv, Xt: pd.DataFrame, categoricas, titulo: str, arquivo, max_display: int = 20):
    import shap
    nomes = [nome_legivel(c, categoricas) for c in Xt.columns]
    plt.close("all")
    shap.summary_plot(np.asarray(sv), Xt.to_numpy(), feature_names=nomes,
                      max_display=max_display, show=False, plot_size=(11, 9))
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("Valor SHAP (impacto na previsão, escala log do prêmio)", fontsize=12)
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_title(titulo, fontsize=13)
    if len(fig.axes) > 1:  # barra de cores
        cb = fig.axes[-1]
        cb.set_ylabel("Valor da variável", fontsize=11)
        try:
            cb.set_yticks([cb.get_ylim()[0], cb.get_ylim()[1]])
            cb.set_yticklabels(["Baixo", "Alto"])
        except Exception:
            pass
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def shap_barras_agregadas(tab: pd.DataFrame, titulo: str, arquivo):
    """Barras da importância agregada por variável (dummies somadas com sinal)."""
    t = tab.sort_values("shap_medio_abs_agregado")
    rot = [ROTULOS_VAR.get(v, v) for v in t["variavel"]]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(t) + 1.2))
    ax.barh(rot, t["shap_medio_abs_agregado"], color="#3b6ea5")
    for y, v in enumerate(t["shap_medio_abs_agregado"]):
        ax.text(v, y, f" {v:.3f}".replace(".", ","), va="center", fontsize=10)
    ax.set_xlabel("Média do |SHAP| agregado por variável (escala log do prêmio)")
    ax.set_title(titulo)
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.margins(x=0.15)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)
