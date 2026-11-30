"""GLM Gamma com link log ajustado por IRLS em blocos (pouca memória).

Por que não o statsmodels: o IRLS dele resolve cada passo com np.linalg.lstsq
sobre a matriz inteira (2,6 mi x ~60). Isso exige várias cópias de mais de 1 GB e
deu MemoryError. Aqui cada passo acumula apenas X'WX (p x p) e X'Wz bloco a bloco
e resolve o sistema p x p (equações normais). O estimador é o mesmo (máxima
verossimilhança da família Gamma, link log).

Gamma + link log: o peso de trabalho do IRLS é constante e igual ao peso a priori
(var_weights), pois (dmu/deta)^2 / V(mu) = mu^2 / mu^2 = 1.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

BLOCO = 200_000


class GLMGammaLog:
    def __init__(self, max_iter: int = 100, tol: float = 1e-8, verbose: bool = True):
        self.max_iter, self.tol, self.verbose = max_iter, tol, verbose

    # ------------------------------------------------------------------ util
    @staticmethod
    def _eta(X, b):
        out = np.empty(X.shape[0])
        for i in range(0, X.shape[0], BLOCO):
            out[i:i + BLOCO] = X[i:i + BLOCO].astype(np.float64) @ b
        return out

    @staticmethod
    def _deviance(y, mu, w):
        return float(2 * np.sum(w * (-np.log(y / mu) + (y - mu) / mu)))

    def _normais(self, X, w, z):
        p = X.shape[1]
        XtWX, XtWz = np.zeros((p, p)), np.zeros(p)
        for i in range(0, X.shape[0], BLOCO):
            Xc = X[i:i + BLOCO].astype(np.float64)
            wc = w[i:i + BLOCO]
            XtWX += Xc.T @ (Xc * wc[:, None])
            XtWz += Xc.T @ (wc * z[i:i + BLOCO])
        return XtWX, XtWz

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, var_weights=None, offset=None, nomes=None):
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.float64)
        n, p = X.shape
        w = np.ones(n) if var_weights is None else np.asarray(var_weights, dtype=np.float64)
        off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
        assert np.all(y > 0), "Gamma exige y > 0"

        # ponto inicial: só o intercepto (assume que a 1ª coluna é a constante)
        b = np.zeros(p)
        b[0] = np.log(np.sum(w * y / np.exp(off)) / np.sum(w))
        eta_x = self._eta(X, b)
        mu = np.exp(eta_x + off)
        dev = self._deviance(y, mu, w)
        self.historico_ = [dev]
        for it in range(1, self.max_iter + 1):
            z = eta_x + (y - mu) / mu
            XtWX, XtWz = self._normais(X, w, z)
            b_novo = np.linalg.solve(XtWX, XtWz)
            passo = 1.0
            while True:  # step-halving se a deviance piorar
                b_try = b + passo * (b_novo - b)
                eta_try = self._eta(X, b_try)
                mu_try = np.exp(eta_try + off)
                dev_try = self._deviance(y, mu_try, w)
                if np.isfinite(dev_try) and dev_try <= dev * (1 + 1e-12) or passo < 1e-4:
                    break
                passo /= 2
            b, eta_x, mu = b_try, eta_try, mu_try
            mudanca = abs(dev - dev_try) / max(abs(dev_try), 1e-12)
            dev = dev_try
            self.historico_.append(dev)
            if self.verbose:
                print(f"  IRLS iter {it:3d}  deviance={dev:,.4f}  passo={passo:g}")
            if mudanca < self.tol:
                break
        self.n_iter_ = it
        self.convergiu_ = mudanca < self.tol

        # inferência
        XtWX, _ = self._normais(X, w, np.zeros(n))
        self.params_ = b
        self.nomes_ = list(nomes) if nomes is not None else [f"x{i}" for i in range(p)]
        self.deviance_ = dev
        self.escala_ = float(np.sum(w * ((y - mu) / mu) ** 2) / (n - p))  # φ de Pearson
        cov = self.escala_ * np.linalg.inv(XtWX)
        self.bse_ = np.sqrt(np.diag(cov))
        self.pvalues_ = 2 * norm.sf(np.abs(b / self.bse_))
        s = self.escala_
        llf = np.sum((w / s) * np.log(w * y / (mu * s)) - w * y / (mu * s) - np.log(y) - gammaln(w / s))
        self.llf_ = float(llf)
        self.aic_ = float(-2 * llf + 2 * p)
        # deviance nula: modelo só com intercepto (+ offset)
        mu0 = np.exp(np.log(np.sum(w * y / np.exp(off)) / np.sum(w)) + off)
        self.null_deviance_ = self._deviance(y, mu0, w)
        return self

    def predict(self, X, offset=None):
        eta = self._eta(np.asarray(X), self.params_)
        if offset is not None:
            eta = eta + np.asarray(offset, dtype=np.float64)
        return np.exp(eta)
