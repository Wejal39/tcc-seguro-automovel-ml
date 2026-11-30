"""
Configuração central do projeto (caminhos relativos + parâmetros globais).

Nenhum caminho absoluto do Windows é usado. Por padrão:
    <raiz do projeto>/dados/       -> CSV/XLSX de entrada
    <raiz do projeto>/resultados/  -> tabelas, JSONs, figuras e modelos gerados

Se preferir não copiar o dataset de 500 MB, defina a variável de ambiente
TCC_DADOS_DIR apontando para a pasta onde ele está (ex.: no terminal do VS Code,
`set TCC_DADOS_DIR=..\\IC Professor Martony\\Teste seguros\\Seguros`).
"""
from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DADOS = Path(os.environ.get("TCC_DADOS_DIR", RAIZ / "dados"))
RESULTADOS = Path(os.environ.get("TCC_RESULTADOS_DIR", RAIZ / "resultados"))
FIGURAS = RESULTADOS / "figuras"
MODELOS = RESULTADOS / "modelos"

ARQ_AUTOSEG = DADOS / "dataset_autoseg.csv"
ARQ_FRAUDE = DADOS / "Worksheet in Case Study question 2.xlsx"

SEED = 42

# ----------------------------------------------------------------------------
# Precificação (AUTOSEG)
# ----------------------------------------------------------------------------
# Nomes REAIS das colunas no CSV: 'premio1' e 'exposicao1' (dígito 1).
COL_PREMIO = "premio1"
COL_EXPOSICAO = "exposicao1"
COL_GRUPO = "cod_modelo"
COL_TEMPO = "envio"

# Estratégia de divisão treino/teste: "grupo" (GroupShuffleSplit por cod_modelo)
# ou "tempo" (treino = envios anteriores, teste = último envio).
ESTRATEGIA_SPLIT = os.environ.get("TCC_SPLIT", "grupo")
TEST_SIZE = 0.2

# Variáveis conhecidas no momento da cotação.
VARS_CATEGORICAS = ["categoria_veiculo", "regiao", "sexo"]
VARS_NUMERICAS = ["ano_modelo", "is_media", "idade_ord", "idade_nao_inf"]
# cod_modelo só entra como feature se você decidir explicitamente (alta
# cardinalidade; e, com split por grupo, os modelos do teste nunca foram vistos).
USAR_COD_MODELO = False

# Colunas que NUNCA podem entrar em X (vazamento: sinistros do mesmo período,
# o próprio prêmio/exposição e chaves de agrupamento/tempo).
PADROES_VAZAMENTO = ("freq_sin", "indeniz")
COLS_PROIBIDAS = {COL_PREMIO, COL_EXPOSICAO, "premio_medio", COL_TEMPO}

MAPA_IDADE = {
    "Entre 18 e 25 anos": 1,
    "Entre 26 e 35 anos": 2,
    "Entre 36 e 45 anos": 3,
    "Entre 46 e 55 anos": 4,
    "Maior que 55 anos": 5,
}

# Tuning (RandomizedSearchCV)
N_AMOSTRA_TUNING = int(os.environ.get("TCC_N_TUNING", 400_000))  # entre 300k e 500k
N_ITER_TUNING = int(os.environ.get("TCC_N_ITER", 20))            # entre 15 e 20
N_SPLITS_TUNING = 3
XGB_OBJETIVO = "reg:tweedie"         # alternativa: "reg:gamma"
TWEEDIE_POWER = 1.5

# Random Forest: hiperparâmetros do GridSearch já executado em 2026-09-13
# (modelos_salvos/best_params_gridsearch_2026-09-13.json). Mantidos fixos para não
# repetir ~4h de busca; mude TUNAR_RF para True se quiser refazer a busca.
RF_PARAMS = {"n_estimators": 50, "max_depth": 12, "min_samples_split": 5}
TUNAR_RF = False

# Reaproveitar o modelo sem regiao já treinado no script 03 (1 = refazer a busca)
REFAZER_BUSCA = os.environ.get("TCC_REFAZER_BUSCA", "0") == "1"

# SHAP
N_AMOSTRA_SHAP = 5_000

# ----------------------------------------------------------------------------
# Fraude
# ----------------------------------------------------------------------------
# Custos em UNIDADES MONETÁRIAS (a planilha é um estudo de caso didático, sem moeda
# definida e sem relação com a AUTOSEG). Por isso os custos são definidos como
# FRAÇÃO do valor médio do sinistro fraudulento (V), calculado no treino:
#   custo_auditoria = CUSTO_AUDITORIA_FRAC * V  (investigação de um sinistro)
#   custo_fp_extra  = CUSTO_FP_FRAC * V         (custo adicional de auditar um sinistro
#                                                legítimo: atraso, atrito, risco de cancelamento)
# Cenário base (hipótese declarada no texto) + análise de sensibilidade abaixo.
CUSTO_AUDITORIA_FRAC = float(os.environ.get("TCC_CUSTO_AUDITORIA_FRAC", 0.03))
CUSTO_FP_FRAC = float(os.environ.get("TCC_CUSTO_FP_FRAC", 0.10))
SENSIB_AUDITORIA_FRAC = (0.01, 0.03, 0.05)
SENSIB_FP_FRAC = (0.0, 0.05, 0.10, 0.20)
# valor_medio_sinistro é calculado no treino (média de total_claim_amount das
# fraudes); defina aqui um número para sobrescrever.
VALOR_MEDIO_SINISTRO = None


def criar_pastas() -> None:
    for p in (RESULTADOS, FIGURAS, MODELOS):
        p.mkdir(parents=True, exist_ok=True)
