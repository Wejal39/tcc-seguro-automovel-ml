# Aprendizado de máquina aplicado ao seguro automóvel: precificação com dados da SUSEP e detecção de fraude

Código do Trabalho de Conclusão de Curso de **Wellington Alves** no Curso Superior de Tecnologia em Gestão de Dados
(CEAD/UFPI), sob orientação do Prof. Me. Jordão Frazão Soares (2026).

- **Módulo I – Precificação:** prêmio médio anual por veículo exposto (base AUTOSEG/SUSEP, período 2021A), com
  Regressão Linear, Random Forest, XGBoost Tweedie e GLM Gamma; métricas atuariais (MAE ponderado, deviance, Gini, lift),
  SHAP e análise de equidade (preço sem efeito direto de sexo e de região).
- **Módulo II – Fraude:** classificação de sinistros suspeitos (estudo de caso didático, 1.000 sinistros) com XGBoost
  regularizado e limiar escolhido por custo, com análise de sensibilidade.

## Dados

Os dados **não** estão todos neste repositório. Coloque-os em `dados/` (ou aponte `TCC_DADOS_DIR` para a pasta):

| Arquivo | Origem | Neste repositório |
|---|---|---|
| `dataset_autoseg.csv` (~490 MB) | BAPTISTA, R. *Car Insurance Policies from Brazil*. Kaggle, 2023. <https://www.kaggle.com/datasets/ex0ticone/car-insurance-policies-from-brazil> (dados do Sistema AUTOSEG da SUSEP) | Não (excede o limite do GitHub) |
| `Worksheet in Case Study question 2.xlsx` | Kaggle: <https://www.kaggle.com/code/addiyo/insurance-fraud-detection-final-kaggle-ai-agent> | Sim |

A pasta `resultados/` traz as tabelas (`.csv`/`.json`) e as figuras da execução final usada no texto do TCC.
Modelos treinados (`resultados/modelos/`) e o cache da base preparada (`resultados/cache/`) não são versionados:
são recriados por `python run_all.py`.

## 1. Estrutura

```
TCC Frazão/
├── config.py                      # caminhos relativos (dados/, resultados/) e parâmetros globais
├── run_all.py                     # execução única: 01 → 05 → 02 → 03 → 04
├── 01_precificacao.py             # LR, RF e XGBoost Tweedie sem vazamento, com peso de exposição
├── 02_retroalimentacao_demo.py    # loop Fraude → Precificação (só DEMONSTRAÇÃO CONCEITUAL)
├── 03_shap_regiao_fairness.py     # SHAP com/sem regiao + preço sem efeito direto de sexo/regiao
├── 04_glm_gamma.py                # GLM Gamma (var_weights e offset), mesmo alvo e split
├── 05_fraude.py                   # fraude: XGB regularizado, StratifiedKFold, limiar por custo
├── gerar_figuras_shap.py          # regera só as figuras SHAP (português, sem cortes) com os modelos salvos
├── nucleo/
│   ├── dados.py      # leitura (on_bad_lines='warn' + contagem), idade ordinal, alvo/peso, checagem de vazamento
│   ├── split.py      # GroupShuffleSplit por cod_modelo ou split temporal por envio
│   ├── modelos.py    # Pipelines (imputação dentro do Pipeline), RandomizedSearchCV + GroupKFold
│   ├── metricas.py   # MAE/R² ponderados, deviances Gamma/Tweedie, Gini normalizado, lift por decil
│   ├── fairness.py   # preco_sem_sexo (só entre F e M) / preco_sem_regiao
│   ├── glm.py        # GLM Gamma log por IRLS em blocos (pouca memória)
│   ├── graficos.py   # figuras SHAP em português (beeswarm e barras agregadas)
│   └── base.py       # prepara a base uma vez e guarda em cache (mesmo split para todos os scripts)
├── tests/test_metricas.py         # checagens matemáticas do Gini/Lorenz e do lift
├── tests/test_glm.py              # IRLS do GLM Gamma conferido contra o scikit-learn
├── dados/                         # coloque aqui os dados (ou use TCC_DADOS_DIR)
└── resultados/                    # gerado: *.csv, *.json, figuras/, modelos/, cache/
```

## 2. Como executar

```bash
pip install -r requirements.txt
# opção A: copiar dataset_autoseg.csv e "Worksheet in Case Study question 2.xlsx" para dados/
# opção B (Windows, sem copiar 500 MB):
set TCC_DADOS_DIR=..\IC Professor Martony\Teste seguros\Seguros
python run_all.py            # tudo
python run_all.py 01         # só uma etapa
python tests/test_metricas.py
```

Outras variáveis de ambiente: `TCC_SPLIT=tempo` (split temporal por `envio`), `TCC_N_TUNING`
(tamanho da amostra de tuning, padrão 400.000), `TCC_N_ITER` (padrão 20), `TCC_CUSTO_AUDITORIA_FRAC` e `TCC_CUSTO_FP_FRAC`.
A base preparada fica em `resultados/cache/`. Apague essa pasta se mudar o pré-processamento.

## 3. O que mudou em cada arquivo original

| Original | Novo | Principais alterações |
|---|---|---|
| `Subscricao_Precificacao_CORRIGIDO - Seguros.ipynb` e `..._v2_retroalimentacao.ipynb` (seções 0–15) | `01_precificacao.py` | ver 3.1 |
| `..._v2_retroalimentacao.ipynb` (seções 16–19) | `02_retroalimentacao_demo.py` | ver 3.2 |
| `Subscricao_Precificacao_SHAP_regiao.ipynb` | `03_shap_regiao_fairness.py` | ver 3.3 |
| `GLM_Gamma_isolado.ipynb` | `04_glm_gamma.py` | ver 3.4 |
| `Sinistros_Fraude_CORRIGIDO - Seguros.ipynb` | `05_fraude.py` | ver 3.5 |

### 3.1 Precificação (`01` + `nucleo/`)
- **Vazamento removido:** `X` não tem mais `freq_sin1..4`, `freq_sin9`, `indeniz1..4`, `indeniz9`, `premio1`,
  `exposicao1`, `premio_medio`, `cod_modelo` nem `envio`. Um `assert` (`checar_sem_vazamento`) impede que essas colunas voltem.
  Antes, `exposicao1` era a variável mais importante e `indeniz1`/`freq_sin1` estavam no top 15 de SHAP.
- **Features (conhecidas na cotação):** `categoria_veiculo`, `regiao`, `sexo`, `ano_modelo`, `is_media`, `idade_ord`, `idade_nao_inf`.
  `cod_modelo` só entra se `USAR_COD_MODELO=True` em `config.py` (desligado por padrão: é a chave do split por grupo).
- **Alvo e peso:** filtro `exposicao1 > 0` e `premio1 > 0`; `y = premio1 / exposicao1`; `w = exposicao1` vai
  para todos os `fit()` (LR, RF, XGB), para o scorer do `RandomizedSearchCV` (via *metadata routing*) e para todas as métricas.
- **Idade:** `pd.to_numeric(errors='coerce')`, que zerava 100% da coluna (por isso o SHAP de idade dava 0,000), foi trocado por
  `MAPA_IDADE` (1–5) + `idade_nao_inf`, e `idade_ord` recebe `fillna(0)`. `value_counts()` é impresso antes.
- **Limpeza:** removidos `global X, y`, o renomeio forçado da 1ª coluna numérica (agora `assert 'premio1' in df.columns`),
  `X.fillna(X.median())` e `y.fillna(y.median())`. A imputação (mediana) fica no `Pipeline`, ajustada só no treino.
  `on_bad_lines='warn'`, e a contagem de linhas descartadas vai para `resultados/precificacao_preparacao.json`.
  `ano_modelo = 0` (inválido) vira NaN e é imputado no Pipeline.
- **Split:** `GroupShuffleSplit` por `cod_modelo` (20% teste) ou temporal (`TCC_SPLIT=tempo`: teste = último `envio`).
  Tuning com `GroupKFold(n_splits=3)`.
- **XGBoost:** `objective='reg:tweedie'`, `tweedie_variance_power=1.5` (ou `reg:gamma` em `config.py`).
  `RandomizedSearchCV` com `n_iter=20` em 400 mil linhas do treino, depois treino final na base de treino completa.
- **Random Forest:** usa os hiperparâmetros do GridSearch de 13/09 (`max_depth=12, min_samples_split=5, n_estimators=50`),
  agora com `sample_weight`. Para refazer a busca, use `TUNAR_RF=True`.
- **Métricas (ponderadas):** MAE, R², `mean_gamma_deviance`, `mean_tweedie_deviance`, Gini e Gini normalizado (curva de Lorenz
  ordenada, área pelo trapézio, empates agregados; testado em `tests/`), razão prêmio previsto/observado, lift por decil de exposição,
  e MAE de treino × teste para avaliar overfitting.
- **Saídas:** `precificacao_metricas.csv`, `precificacao_lift_decis.csv`, `precificacao_best_params.json`,
  `precificacao_colunas_X.json`, `precificacao_xgb_busca_cv.csv`, `precificacao_importancia_xgb.csv`, figuras de Lorenz e lift, modelos `.joblib`.

### 3.2 Retroalimentação (`02`)
O score antes era ligado aos segurados por decis de `freq_sin*` (vazamento). Agora ele é sorteado da distribuição de
probabilidades do modelo de fraude **sem usar nenhuma coluna do AUTOSEG**. Isso demonstra o encadeamento
Módulo II → feature → Módulo I, mas por construção o score não traz sinal. O resultado vai para
`retroalimentacao_DEMONSTRACAO.csv` e nunca entra na tabela principal.

### 3.3 SHAP e fairness (`03`)
- Modelo **com** `regiao` = XGB do `01`. Modelo **sem** `regiao` = mesma busca (mesma amostra, distribuições, GroupKFold e semente) e mesmo treino final.
- SHAP numa amostra fixa de 5.000 linhas do teste (`random_state=42`). As dummies são agregadas **preservando o sinal**
  (a coluna antiga, soma de |SHAP| por dummy, aparece ao lado para comparação). No objetivo Tweedie, os valores SHAP estão na escala log.
- Fairness formal, para `sexo` e `regiao`: (a) modelo completo; (b) preço sem efeito direto (média das previsões fixando cada categoria,
  ponderada pela proporção de exposição na carteira de treino; para sexo, só entre F e M, porque `J` é pessoa jurídica);
  (c) modelo **re-treinado sem a variável**, com a mesma busca. A tabela por grupo traz as três versões lado a lado.
  Saídas: `fairness_metricas.csv`, `fairness_por_grupo_{sexo,regiao}.csv`, `shap_importancia_agregada.csv`, `shap_regiao_comparacao_metricas.csv`.

### 3.4 GLM Gamma (`04`)
Usa o mesmo alvo, peso e split. O ajuste é feito por um IRLS próprio em blocos (`nucleo/glm.py`), porque o do statsmodels
deu `MemoryError` na base completa. O estimador é o mesmo, conferido contra o `GammaRegressor` do scikit-learn em `tests/test_glm.py`.
São ajustadas duas formulações: `var_weights = exposição` e `premio1` com `offset = log(exposição)`.
**Saíram** o corte de prêmios < R$ 1 (o filtro `> 0` já é aplicado a todos os modelos) e o teto nas previsões. Previsões extremas
são só contadas. O R² de −132 do notebook antigo provavelmente vinha da extrapolação do link log sobre colunas de cauda pesada
(`indeniz*`, que também eram vazamento). Agora só `is_media` entra em log (elasticidade). Saídas: `glm_gamma_metricas.csv` (com deviance, null deviance, φ, AIC),
`glm_gamma_coeficientes.csv` e `glm_gamma_lift_decis.csv`.

### 3.5 Fraude (`05`)
- Removida a EDA de `sinistros_fatais.csv` (o arquivo não é mais lido).
- XGBoost regularizado: grade `max_depth ∈ {3,4}`, `min_child_weight ∈ {5,10}`, `reg_lambda ∈ {1,5,10}`, com early stopping (100 rodadas)
  em cada dobra de validação do `StratifiedKFold(5)` **do treino** (`n_estimators` = mediana das melhores iterações, mínimo 20). O teste só é usado na avaliação final.
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` gera AUC de CV e probabilidades OOF.
- O limiar é escolhido nas OOF minimizando `custo = custo_auditoria × (VP+FP) + custo_fp_extra × FP + valor_medio_sinistro × FN`
  (`valor_medio_sinistro` = média de `total_claim_amount` das fraudes do treino). As métricas também saem no limiar 0,5.
- Saídas: `fraude_metricas.csv`, `fraude_curva_custo_limiar_OOF.csv`, `fraude_best_params.json`, `fraude_colunas_X.json`,
  `fraude_probabilidades_teste.csv` (usado pelo `02`), `fraude_sensibilidade_custos.csv` e `figuras/fraude_roc.png`.

## 4. Pontos que dependem da estrutura exata dos dados (conferir)
1. **Nomes das colunas:** no CSV real elas se chamam `premio1`, `exposicao1`, `freq_sin9` e `indeniz9` (dígitos). As diretrizes
   escritas como `premiol`, `exposicaol` e `freq_sing` foram interpretadas como esses nomes.
2. **`idade`:** o mapeamento cobre as 5 faixas, e qualquer outro valor ("Não informada", NaN) vira `idade_nao_inf=1`. Confira o `value_counts()` impresso.
3. **`envio`:** o split temporal ordena os valores como texto (`2020B` < `2021A`) e exige pelo menos dois envios.
4. **`is_media = 0`** é tratado como valor válido. Se for "sem informação", trate como NaN em `nucleo/dados.py`.
5. **Custos da fraude (unidades monetárias):** a planilha é um estudo de caso didático, sem moeda definida. Os custos são
   frações do sinistro fraudulento médio V (calculado no treino): auditoria = 3% de V e custo extra de auditar um sinistro
   legítimo = 10% de V (cenário base, hipótese declarada). `fraude_sensibilidade_custos.csv` repete a escolha do limiar para
   auditoria ∈ {1, 3, 5}% de V e falso positivo ∈ {0, 5, 10, 20}% de V. Para mudar o cenário base, use
   `TCC_CUSTO_AUDITORIA_FRAC` e `TCC_CUSTO_FP_FRAC`.
6. **Memória e tempo:** RF e GLM usam a base completa de treino (~2,6 mi linhas × ~60 colunas após one-hot). Reserve alguns GB de RAM.
7. **Números antigos** (R² 0,8612, MAE R$ 763,30 etc.) **não são comparáveis** com os novos: o alvo agora é prêmio por exposição e o vazamento foi removido.

## 5. Arquivos da pasta de origem não refatorados
`Sinistros + Fraude/` e `Subscrição + Precificação/` têm versões anteriores (`*_FINAL.ipynb`, `sinistros_&_fraude.py`)
que já tinham sido substituídas pelos notebooks de `Seguros/`. `Reservas + Solvência/`, `Porto Seguro/` e `Pesquisa/`
só têm datasets e links do Kaggle. Os `.pkl` de `Seguros/modelos_salvos/` foram treinados com vazamento e não são reutilizados.
