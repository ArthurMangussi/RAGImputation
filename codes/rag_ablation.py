# -*- coding: utf-8 -*-
from __future__ import annotations

# =============================================================================
# Aeronautics Institute of Technologies (ITA) - Brazil
# University of Coimbra (UC) - Portugal
# Arthur Dantas Mangussi - mangussiarthur@gmail.com
# =============================================================================

"""
Variantes do RAGImputer para o estudo de ablation.

Cada variante troca UM componente e mantém o resto igual:

    retrieval   = "none"        -> [LLM]                 zero-shot, sem exemplos
                  "random"      -> [LLM+RandomRAG]       k linhas completas sorteadas
                  "euclidean"   -> [LLM+EuclideanRAG]    distância euclidiana mascarada, pesos uniformes
                  "correlation" -> [LLM+CorrelationRAG]  o método completo (RAGImputer original)
                  "graph"       -> [LLM+GraphRAG]        grafo kNN das linhas completas do treino;
                                                         3k candidatos re-ranqueados por Personalized PageRank
    feature_graph = True        -> acrescenta ao prompt o grafo de dependências entre atributos
                                   (correlações estimadas no treino)
    generator   = "llm"             (padrão)
                  "neighbour_mean"  -> controle sem LLM: média dos vizinhos recuperados
    anonymize_features / hide_dataset_name -> removem o conhecimento prévio do LLM
                                   (nomes das colunas e nome do dataset)

Garantias para a comparação ser justa:
  * retrieval="correlation" sem feature_graph gera EXATAMENTE o prompt do método
    (chama _build_rag_prompt original).
  * fallback igual em todas as variantes (média do treino). No RAGImputer original o
    fallback é a média dos vizinhos, o que colocaria recuperação dentro do braço [LLM].
    A taxa de fallback é contada em self.stats_.
  * cache em disco das respostas (chave = api + modelo + repetição + prompt): rodar de
    novo não paga de novo, e prompts idênticos entre variantes recebem a mesma resposta.
"""

import hashlib
import json
import os
import re
import time
import warnings
from typing import Callable, Literal

import numpy as np
import pandas as pd

from algorithms.rag_imputer import RAGImputer, _build_rag_prompt, _parse_llm_response, _serialize_row

_CACHES: dict[str, dict[str, str]] = {}


def _load_cache(path: str) -> dict[str, str]:
    if path not in _CACHES:
        cache = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        cache[rec["k"]] = rec["v"]
                    except (json.JSONDecodeError, KeyError):
                        continue
        _CACHES[path] = cache
    return _CACHES[path]


class AblationRAGImputer(RAGImputer):
    def __init__(
        self,
        retrieval: Literal["none", "random", "euclidean", "correlation", "graph"] = "correlation",
        n_neighbors: int = 5,
        llm_model_name: str = "openai/gpt-4.1-nano",
        llm_api: Literal["open_router", "gemini", "gpt", "claude"] = "open_router",
        dataset_name: str = "Unknown Dataset",
        llm_batch_size: int = 1,
        min_complete_rows: int = 1,
        generator: Literal["llm", "neighbour_mean"] = "llm",
        feature_graph: bool = False,
        feature_graph_tau: float = 0.3,
        feature_graph_max_edges: int = 3,
        graph_k: int = 10,
        graph_alpha: float = 0.15,
        graph_pool: int = 3,
        anonymize_features: bool = False,
        hide_dataset_name: bool = False,
        fallback: Literal["train_mean", "neighbour_mean"] = "train_mean",
        random_state: int = 42,
        repeat: int = 0,
        cache_path: str | None = None,
        llm_fn: Callable[[str], str] | None = None,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            n_neighbors=n_neighbors,
            feature_weighting="uniform" if retrieval == "euclidean" else "correlation",
            llm_model_name=llm_model_name,
            llm_api=llm_api,
            dataset_name=dataset_name,
            llm_batch_size=llm_batch_size,
            min_complete_rows=min_complete_rows,
        )
        self.retrieval = retrieval
        self.generator = generator
        self.feature_graph = feature_graph
        self.feature_graph_tau = feature_graph_tau
        self.feature_graph_max_edges = feature_graph_max_edges
        self.graph_k = graph_k
        self.graph_alpha = graph_alpha
        self.graph_pool = graph_pool
        self.anonymize_features = anonymize_features
        self.hide_dataset_name = hide_dataset_name
        self.fallback = fallback
        self.random_state = random_state
        self.repeat = repeat
        self.cache_path = cache_path
        self.llm_fn = llm_fn
        self.max_retries = max_retries

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, X, y=None) -> "AblationRAGImputer":
        if self.retrieval not in {"none", "random", "euclidean", "correlation", "graph"}:
            raise ValueError(f"retrieval inválido: {self.retrieval}")
        X_arr = self._to_numpy(X)
        # anonimizar = passar ndarray -> o RAGImputer usa x0, x1, ...
        super().fit(X_arr if self.anonymize_features else X)
        self.train_mean_ = np.nanmean(X_arr, axis=0)

        if self.feature_graph:
            # correlação par a par (usa todas as linhas observadas, não só as completas)
            corr = pd.DataFrame(X_arr).corr().to_numpy()
            self.feature_corr_ = np.nan_to_num(corr, nan=0.0)
        if self.retrieval == "graph":
            self._build_row_graph()
        return self

    def _build_row_graph(self) -> None:
        """Grafo kNN simétrico sobre as linhas completas do treino (todas as colunas),
        pesos gaussianos e matriz de transição para o Personalized PageRank."""
        from scipy import sparse
        from sklearn.neighbors import NearestNeighbors

        C = self.context_store_
        n = len(C)
        kk = min(self.graph_k + 1, n)
        if kk < 2:
            self.transition_T_ = None
            return
        dist, ind = NearestNeighbors(n_neighbors=kk).fit(C).kneighbors(C)
        dist, ind = dist[:, 1:], ind[:, 1:]
        sigma = float(np.median(dist[:, -1])) or 1.0
        w = np.exp(-(dist ** 2) / (sigma ** 2))
        rows = np.repeat(np.arange(n), kk - 1)
        A = sparse.csr_matrix((w.ravel(), (rows, ind.ravel())), shape=(n, n))
        A = A.maximum(A.T)
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
        P = sparse.diags(1.0 / deg) @ A          # linha-estocástica
        self.transition_T_ = P.T.tocsr()

    # ------------------------------------------------------------------
    # retrieval
    # ------------------------------------------------------------------
    def transform(self, X, y=None) -> np.ndarray:
        self._rng = np.random.default_rng([self.random_state, self.repeat])
        self.stats_ = dict(llm_calls=0, prompt_chars=0, rows=0, missing_cells=0,
                           fallback_cells=0, parse_failures=0, llm_errors=0)
        return super().transform(X, y)

    def _retrieve(self, query_row, missing_mask, k):
        n = len(self.context_store_)
        if self.retrieval == "none":
            return np.array([], dtype=int), np.array([])
        if self.retrieval == "random":
            idx = self._rng.choice(n, size=min(k, n), replace=False)
            return idx, np.full(len(idx), np.nan)
        if self.retrieval in ("euclidean", "correlation"):
            return super()._retrieve(query_row, missing_mask, k)
        # graph: um conjunto de candidatos maior (graph_pool * k) pela distância ponderada por
        # correlação nos atributos observados; Personalized PageRank a partir dele no grafo
        # das linhas completas (perfil inteiro); ficam os k candidatos com maior PPR, isto é,
        # os mais sustentados pela vizinhança dos demais candidatos (consenso no grafo).
        pool, d = super()._retrieve(query_row, missing_mask, min(self.graph_pool * k, n))
        if getattr(self, "transition_T_", None) is None or len(pool) <= k:
            return pool[:k], d[:k]
        s = np.zeros(n)
        s[pool] = 1.0 / (d + 1e-6)
        s /= s.sum()
        r = s.copy()
        a = self.graph_alpha
        for _ in range(200):
            r_new = a * s + (1 - a) * (self.transition_T_ @ r)
            if np.abs(r_new - r).sum() < 1e-10:
                r = r_new
                break
            r = r_new
        order = pool[np.argsort(-r[pool])[:k]]
        return order, r[order]

    # ------------------------------------------------------------------
    # prompt
    # ------------------------------------------------------------------
    def _dependency_text(self, mask: np.ndarray, col_names: list[str]) -> str:
        lines = []
        obs = np.where(~mask)[0]
        for j in np.where(mask)[0]:
            r = self.feature_corr_[j, obs]
            keep = np.argsort(-np.abs(r))[: self.feature_graph_max_edges]
            edges = [f"{col_names[obs[i]]} (r={r[i]:+.2f})" for i in keep
                     if abs(r[i]) >= self.feature_graph_tau]
            lines.append(f"{col_names[j]} <- " + (", ".join(edges) if edges else "no strong dependency"))
        return "; ".join(lines)

    def _build_prompt(self, batch_data: list[dict], col_names: list[str]) -> str:
        ds = "Unknown Dataset" if self.hide_dataset_name else self.dataset_name
        use_ctx = self.retrieval != "none"
        if use_ctx and not self.feature_graph:
            return _build_rag_prompt(ds, batch_data, col_names)   # prompt do método, sem mudanças

        headers_str = ", ".join(col_names)
        if use_ctx:
            intro = ("Your task is to impute missing values in a target record by synthesizing your internal "
                     "knowledge of the dataset's distributions with the provided reference context.")
            steps = (f"    1. Analyze the INPUT TO COMPLETE.\n"
                     f"    2. Evaluate the REFERENCE DATA provided via retrieval.\n"
                     f"    3. Decide: Should the missing value follow the specific pattern of the retrieved "
                     f"neighbors, or the general statistical trend of the {ds} dataset?\n"
                     f"    4. Fill all missing values.")
        else:
            intro = ("Your task is to impute missing values in a target record using your internal "
                     "knowledge of the dataset's distributions.")
            steps = (f"    1. Analyze the INPUT TO COMPLETE.\n"
                     f"    2. Use the general statistical trend of the {ds} dataset and the observed values.\n"
                     f"    3. Fill all missing values.")
        if self.feature_graph:
            steps += ("\n    The FEATURE DEPENDENCIES list, for each missing column, the observed columns most "
                      "correlated with it in the training data (Pearson r). Use them.")

        prompt = f"""
    You are an expert data analyst specializing in the {ds} dataset.
    {intro}

    SCHEMA:
    - Total Columns: {len(col_names)}
    - Headers: {headers_str}

    TASK LOGIC:
{steps}

    CONSTRAINTS:
    - DO NOT execute Python.
    - DO NOT provide explanations.
    - NO 'NaN', 'None', or '?' values in the output.
    - Maintain the exact column count and order.

    ---
    """
        for i, data in enumerate(batch_data):
            prompt += f"\n[TASK {i+1}]\n"
            if use_ctx:
                prompt += f"CONTEXT (Similar Records): \n{data['context_rows']}\n"
            if self.feature_graph:
                prompt += f"FEATURE DEPENDENCIES: {data['dependencies']}\n"
            prompt += f"QUERY (Target Record): {data['missing_row_text']}\n"
            prompt += f"TARGET COLUMNS: {data['missing_cols']}\n"
        prompt += f"""
    OUTPUT FORMAT:
    Return only a CSV code block containing exactly {len(batch_data)} rows.

    ```csv
    {headers_str}
    """
        return prompt

    # ------------------------------------------------------------------
    # geração
    # ------------------------------------------------------------------
    def _llm_impute_batch(self, batch_rows, batch_missing_masks, batch_neighbour_indices, col_names):
        n_missing = int(sum(m.sum() for m in batch_missing_masks))
        self.stats_["rows"] += len(batch_rows)
        self.stats_["missing_cells"] += n_missing

        if self.generator == "neighbour_mean":
            out = []
            for row, mask, nn_idx in zip(batch_rows, batch_missing_masks, batch_neighbour_indices):
                res = row.copy()
                ref = self.context_store_[nn_idx].mean(axis=0) if len(nn_idx) else self.train_mean_
                res[mask] = ref[mask]
                out.append(res)
            return out

        batch_data = []
        for row, mask, nn_idx in zip(batch_rows, batch_missing_masks, batch_neighbour_indices):
            d = {
                "missing_row_text": _serialize_row(row, col_names, mask_nan=mask),
                "context_rows": [self.context_texts_[i] for i in nn_idx],
                "missing_cols": [col_names[i] for i in np.where(mask)[0]],
            }
            if self.feature_graph:
                d["dependencies"] = self._dependency_text(mask, col_names)
            batch_data.append(d)

        prompt = self._build_prompt(batch_data, col_names)
        try:
            response = self._call_llm(prompt)
        except Exception as exc:          # erro de API depois das tentativas -> fallback
            warnings.warn(f"LLM falhou: {exc}", UserWarning, stacklevel=2)
            self.stats_["llm_errors"] += 1
            response = ""
        parsed = _parse_llm_response(response, col_names)
        if not parsed:
            self.stats_["parse_failures"] += 1

        out = []
        for i, (row, mask, nn_idx) in enumerate(zip(batch_rows, batch_missing_masks, batch_neighbour_indices)):
            res = row.copy()
            vals = parsed[i] if i < len(parsed) else {}
            for j, col in enumerate(col_names):
                if not mask[j]:
                    continue
                v = vals.get(col)
                if v is not None and np.isfinite(v):
                    res[j] = v
                else:
                    self.stats_["fallback_cells"] += 1
                    if self.fallback == "neighbour_mean" and len(nn_idx):
                        res[j] = self.context_store_[nn_idx][:, j].mean()
                    else:
                        res[j] = self.train_mean_[j]
            out.append(res)
        return out

    def _call_llm(self, prompt: str) -> str:
        self.stats_["llm_calls"] += 1
        self.stats_["prompt_chars"] += len(prompt)
        key = hashlib.sha256(
            f"{self.llm_api}|{self.llm_model_name}|{self.repeat}|{prompt}".encode()).hexdigest()
        cache = _load_cache(self.cache_path) if self.cache_path else None
        if cache is not None and key in cache:
            return cache[key]

        last = None
        for attempt in range(self.max_retries):
            try:
                text = self.llm_fn(prompt) if self.llm_fn else super()._call_llm(prompt)
                break
            except Exception as exc:
                last = exc
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"{self.max_retries} tentativas falharam") from last

        if cache is not None:
            cache[key] = text
            with open(self.cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"k": key, "v": text}) + "\n")
        return text


# ---------------------------------------------------------------------------
# Variantes
# ---------------------------------------------------------------------------
# Prioridade 1 (indispensável): só muda a forma de escolher os exemplos do prompt.
VARIANTS_P1 = {
    "LLM": dict(retrieval="none"),
    "LLM+RandomRAG": dict(retrieval="random"),
    "LLM+EuclideanRAG": dict(retrieval="euclidean"),
    "LLM+CorrelationRAG": dict(retrieval="correlation"),        # método completo
}

# Controles sem LLM (custo zero): o LLM acrescenta algo além da recuperação?
VARIANTS_CONTROL = {
    "TrainMean (sem LLM)": dict(retrieval="none", generator="neighbour_mean"),
    "CorrelationRAG-mean (sem LLM)": dict(retrieval="correlation", generator="neighbour_mean"),
    "GraphRAG-mean (sem LLM)": dict(retrieval="graph", generator="neighbour_mean"),
}

# Grafo construído com as linhas completas do treino
VARIANTS_GRAPH = {
    "LLM+GraphRAG": dict(retrieval="graph"),
    "LLM+CorrelationRAG+FeatureGraph": dict(retrieval="correlation", feature_graph=True),
    "LLM+GraphRAG+FeatureGraph": dict(retrieval="graph", feature_graph=True),
}

# Prioridade 2: sensibilidade e origem do ganho
VARIANTS_P2 = {
    "CorrRAG k=1": dict(retrieval="correlation", n_neighbors=1),
    "CorrRAG k=3": dict(retrieval="correlation", n_neighbors=3),
    "CorrRAG k=10": dict(retrieval="correlation", n_neighbors=10),
    "CorrRAG nomes anônimos": dict(retrieval="correlation", anonymize_features=True),
    "CorrRAG sem nome do dataset": dict(retrieval="correlation", hide_dataset_name=True),
    "CorrRAG anônimo total": dict(retrieval="correlation", anonymize_features=True, hide_dataset_name=True),
    "LLM anônimo total": dict(retrieval="none", anonymize_features=True, hide_dataset_name=True),
}

GROUPS = {"p1": VARIANTS_P1, "controle": VARIANTS_CONTROL, "grafo": VARIANTS_GRAPH, "p2": VARIANTS_P2}
FULL_METHOD = "LLM+CorrelationRAG"
