# -*- coding: utf-8 -*-
from __future__ import annotations

# =============================================================================
# Aeronautics Institute of Technologies (ITA) - Brazil
# University of Coimbra (UC) - Portugal
# Arthur Dantas Mangussi - mangussiarthur@gmail.com
# =============================================================================

"""
Cobertor de Markov (Markov blanket) de cada atributo, estimado no treino com faltantes.

Modelo: grafo gaussiano não-direcionado (Gaussian graphical model / Markov random field).
  * Para dados gaussianos com precisão Θ = Σ⁻¹, a aresta j–m existe  ⇔  Θ_jm ≠ 0
    ⇔  X_j e X_m são condicionalmente independentes dado o resto é FALSO.
  * O cobertor de Markov de m é o conjunto dos vizinhos de m no grafo:
        X_m ⟂ X_resto | X_MB(m)
    ou seja, dado o cobertor, nenhum outro atributo traz informação sobre X_m.
  * E[X_m | X_-m] = Σ_j β_mj X_j  com  β_mj = -Θ_mj / Θ_mm  (não-nulo só no cobertor).

Estimação (com faltantes no treino):
  1. padroniza as colunas com média/desvio dos valores observados;
  2. correlação par a par com as linhas em que os dois atributos são observados
     (estimador de Kolar & Xing, 2012) e projeção na matriz positiva-definida mais próxima;
  3. graphical lasso (Friedman, Hastie & Tibshirani, 2008) numa grade de α,
     escolhido por EBIC (Foygel & Drton, 2010).

Na consulta, quando parte do cobertor de m também está faltando na linha, o conjunto
relevante passa a ser o "cobertor efetivo": os atributos observados alcançáveis a partir de
m por caminhos cujos nós intermediários estão todos faltando (marginalizar um nó liga
os seus vizinhos). Os pesos vêm da regressão condicional gaussiana
        β_{m|O} = Σ_mO Σ_OO⁻¹,
que é não-nula exatamente nesse cobertor efetivo, e coincide com -Θ_mj/Θ_mm quando todo
o cobertor é observado.
"""

import warnings
from collections import deque

import numpy as np
import pandas as pd
from sklearn.covariance import graphical_lasso


class MarkovBlanketModel:
    def __init__(self, alphas=None, ebic_gamma: float = 0.5, min_periods: int = 5,
                 eig_floor: float = 1e-4, tol: float = 1e-6, max_iter: int = 200):
        self.alphas = alphas
        self.ebic_gamma = ebic_gamma
        self.min_periods = min_periods
        self.eig_floor = eig_floor
        self.tol = tol
        self.max_iter = max_iter

    # ------------------------------------------------------------------
    def fit(self, X) -> "MarkovBlanketModel":
        X = np.asarray(X, dtype=float)
        n, p = X.shape
        self.n_features_ = p
        self.mean_ = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        self.sd_ = sd
        Z = (X - self.mean_) / sd

        # correlação par a par (Kolar & Xing, 2012)
        R = pd.DataFrame(Z).corr(min_periods=self.min_periods).to_numpy()
        R = np.nan_to_num(R, nan=0.0)
        np.fill_diagonal(R, 1.0)
        R = self._nearest_pd(R)
        self.corr_ = R

        obs = (~np.isnan(X)).astype(float)
        counts = obs.T @ obs
        off = counts[~np.eye(p, dtype=bool)] if p > 1 else np.array([n])
        self.n_eff_ = float(max(np.median(off), 2))

        alphas = self.alphas
        if alphas is None:
            amax = np.max(np.abs(R - np.eye(p))) if p > 1 else 0.5
            alphas = np.geomspace(max(amax, 1e-3) * 0.01, max(amax, 1e-3) * 0.99, 20)

        best = None
        for a in alphas:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cov, prec = graphical_lasso(R, alpha=float(a), max_iter=self.max_iter, tol=1e-4)
            except Exception:
                continue
            if not np.all(np.isfinite(prec)):
                continue
            sign, logdet = np.linalg.slogdet(prec)
            if sign <= 0:
                continue
            E = int((np.abs(np.triu(prec, 1)) > self.tol).sum())
            loglik = 0.5 * self.n_eff_ * (logdet - np.trace(R @ prec))
            ebic = -2 * loglik + E * np.log(self.n_eff_) + 4 * E * self.ebic_gamma * np.log(p)
            if best is None or ebic < best[0]:
                best = (ebic, float(a), cov, prec)
        if best is None:                       # fallback: inversa da correlação, sem esparsidade
            prec = np.linalg.inv(R)
            best = (np.nan, 0.0, R, prec)

        _, self.alpha_, self.covariance_, self.precision_ = best
        d = np.sqrt(np.diag(self.precision_))
        self.partial_corr_ = -self.precision_ / np.outer(d, d)
        np.fill_diagonal(self.partial_corr_, 1.0)
        self.adjacency_ = (np.abs(self.precision_) > self.tol) & ~np.eye(p, dtype=bool)
        self.blankets_ = [np.where(self.adjacency_[m])[0] for m in range(p)]
        self._coef_cache: dict = {}
        return self

    def _nearest_pd(self, R: np.ndarray) -> np.ndarray:
        w, V = np.linalg.eigh((R + R.T) / 2)
        w = np.clip(w, self.eig_floor, None)
        R = V @ np.diag(w) @ V.T
        d = np.sqrt(np.diag(R))
        return R / np.outer(d, d)

    # ------------------------------------------------------------------
    def effective_blanket(self, m: int, missing: np.ndarray) -> np.ndarray:
        """Atributos observados alcançáveis a partir de m passando só por nós faltantes."""
        missing = np.asarray(missing, dtype=bool)
        seen = {m}
        out = set()
        q = deque([m])
        while q:
            u = q.popleft()
            for v in self.blankets_[u]:
                if v in seen:
                    continue
                seen.add(v)
                if missing[v]:
                    q.append(v)
                else:
                    out.add(int(v))
        return np.array(sorted(out), dtype=int)

    def conditional_coef(self, M: np.ndarray, O: np.ndarray) -> np.ndarray:
        """β_{M|O} = Σ_MO Σ_OO⁻¹ (escala padronizada), shape |M| × |O|."""
        key = (tuple(M), tuple(O))
        if key not in self._coef_cache:
            S = self.covariance_
            if len(O) == 0:
                B = np.zeros((len(M), 0))
            else:
                B = np.linalg.solve(S[np.ix_(O, O)], S[np.ix_(O, M)]).T
            if len(self._coef_cache) > 5000:
                self._coef_cache.clear()
            self._coef_cache[key] = B
        return self._coef_cache[key]

    def target_weights(self, m: int, missing: np.ndarray, mass: float = 1.0,
                       effective: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(atributos do cobertor, |β| normalizado) para o alvo m nesta linha.

        effective=True : cobertor efetivo (Eq. 3) e pesos |β_{m|O}| da regressão condicional
                         dado o que está observado na linha.
        effective=False: ablation "sem cobertor efetivo": só os membros observados de MB(m),
                         sem atravessar vizinhos faltantes, com pesos |Θ_mj|/Θ_mm (coeficientes
                         da regressão de x_m no cobertor completo, ignorando o padrão de faltantes).
        mass < 1 mantém só os membros de maior peso que somam essa fração do peso total
        (descarta membros com coeficiente condicional desprezível)."""
        missing = np.asarray(missing, dtype=bool)
        if effective:
            S = self.effective_blanket(m, missing)
        else:
            S = np.array([j for j in self.blankets_[m] if not missing[j]], dtype=int)
        if len(S) == 0:
            return S, np.array([])
        if effective:
            O = np.where(~missing)[0]
            B = self.conditional_coef(np.array([m]), O)[0]
            w = np.abs(B[np.searchsorted(O, S)])
        else:
            w = np.abs(self.precision_[m, S]) / self.precision_[m, m]
        if w.sum() <= 0:
            w = np.ones(len(S))
        w = w / w.sum()
        if mass < 1.0 and len(S) > 1:
            o = np.argsort(-w)
            keep = np.sort(o[: int(np.searchsorted(np.cumsum(w[o]), mass)) + 1])
            S, w = S[keep], w[keep] / w[keep].sum()
        return S, w

    def blanket_table(self, names: list[str] | None = None) -> pd.DataFrame:
        """Tabela global: para cada atributo, o cobertor com correlações parciais e β."""
        p = self.n_features_
        names = names or [f"x{i}" for i in range(p)]
        rows = []
        for m in range(p):
            for j in self.blankets_[m]:
                rows.append(dict(target=names[m], member=names[j],
                                 partial_corr=float(self.partial_corr_[m, j]),
                                 beta_std=float(-self.precision_[m, j] / self.precision_[m, m])))
        return pd.DataFrame(rows)