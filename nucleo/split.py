"""Divisão treino/teste por grupo (cod_modelo) ou por tempo (envio)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config as cfg


def dividir(X: pd.DataFrame, grupos=None, tempo=None, estrategia: str | None = None):
    """Retorna (idx_treino, idx_teste) como arrays de posições.

    - "grupo": GroupShuffleSplit por cod_modelo -> nenhum modelo de veículo
      aparece no treino e no teste ao mesmo tempo.
    - "tempo": treino = todos os envios anteriores; teste = último envio.
    """
    estrategia = estrategia or cfg.ESTRATEGIA_SPLIT
    if estrategia == "grupo":
        assert grupos is not None, "split por grupo exige cod_modelo"
        gss = GroupShuffleSplit(n_splits=1, test_size=cfg.TEST_SIZE, random_state=cfg.SEED)
        tr, te = next(gss.split(X, groups=grupos))
    elif estrategia == "tempo":
        assert tempo is not None, "split temporal exige a coluna envio"
        periodos = sorted(pd.unique(tempo))
        assert len(periodos) >= 2, f"só há um envio ({periodos}); use o split por grupo"
        ultimo = periodos[-1]
        t = np.asarray(tempo)
        tr, te = np.where(t != ultimo)[0], np.where(t == ultimo)[0]
        print(f"Split temporal: treino={periodos[:-1]} | teste={ultimo}")
    else:
        raise ValueError(f"estratégia desconhecida: {estrategia}")
    print(f"Split '{estrategia}': treino={len(tr):,} linhas | teste={len(te):,} linhas")
    return tr, te
