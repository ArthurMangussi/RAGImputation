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
                  "markov_blanket" -> [LLM+MarkovBlanketRAG] distância só no cobertor de Markov
                                                         (efetivo) de cada alvo, pesos |β condicional|
                  "graph"       -> [LLM+GraphRAG]        grafo kNN das linhas completas do treino;
                                                         3k candidatos re-ranqueados por Personalized PageRank
    mb_effective = False        -> ablation: usa só os membros observados de MB(m), sem o cobertor
                                   efetivo (caminhos através de colunas faltantes, Eq. 3)
    mb_mass = 0.8               -> mantém no cobertor só os membros que somam 80% do peso |β|
    mb_restrict_prompt = True   -> (só com markov_blanket) a consulta e os vizinhos entram no prompt
                                   apenas com as colunas-alvo e seus cobertores efetivos: o LLM não vê
                                   atributos condicionalmente irrelevantes (atribuição de entrada exata
                                   e prompts mais curtos)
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

from algorithms.markov_blanket import MarkovBlanketModel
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
        retrieval: Literal["none", "random", "euclidean", "correlation", "graph", "markov_blanket"] = "correlation",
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
        mb_per_target: bool = False,
        mb_bank: Literal["complete", "expanded"] = "complete",
        mb_weighting: Literal["blanket", "marginal"] = "blanket",
        mb_restrict_prompt: bool = False,
        mb_mass: float = 1.0,
        mb_effective: bool = True,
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
        self.mb_per_target = mb_per_target
        self.mb_bank = mb_bank
        self.mb_weighting = mb_weighting
        self.mb_restrict_prompt = mb_restrict_prompt
        self.mb_mass = mb_mass
        self.mb_effective = mb_effective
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
        if self.retrieval not in {"none", "random", "euclidean", "correlation", "graph", "markov_blanket"}:
            raise ValueError(f"retrieval inválido: {self.retrieval}")
        if self.mb_restrict_prompt and self.retrieval != "markov_blanket":
            raise ValueError("mb_restrict_prompt exige retrieval='markov_blanket'")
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
        if self.retrieval == "markov_blanket":
            self.mb_ = MarkovBlanketModel().fit(X_arr)
            if self.mb_bank == "expanded":
                # banco expandido: todas as linhas do treino; cada alvo usa as linhas que
                # observam o alvo e (a maior parte do) seu cobertor
                names = self._get_col_names(self.n_features_in_)
                self.context_store_ = X_arr
                self.context_texts_ = [_serialize_row(r, names, mask_nan=np.isnan(r)) for r in X_arr]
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
                           fallback_cells=0, parse_failures=0, llm_errors=0, mb_empty=0)
        self.evidence_ = []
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
        if self.retrieval == "markov_blanket":
            return self._mb_retrieve(query_row, missing_mask, k)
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
    # cobertor de Markov
    # ------------------------------------------------------------------
    def _mb_weights(self, m: int, mask: np.ndarray):
        if self.mb_weighting == "marginal":   # controle: |r| marginal (Eq. 1-2 do TRAXI) no lugar do cobertor
            S = np.where(~mask)[0]
            w = np.abs(self.mb_.corr_[m, S]) + 0.05
            return S, w / w.sum()
        S, w = self.mb_.target_weights(m, mask, self.mb_mass, self.mb_effective)
        if len(S) == 0:      # nó isolado no grafo: volta para |r| marginal, como no TRAXI
            S = np.where(~mask)[0]
            w = np.abs(self.mb_.corr_[m, S]) + 0.05
            w = w / w.sum()
            if hasattr(self, "stats_"):
                self.stats_["mb_empty"] += 1
        return S, w

    def _mb_dist2(self, q, S, w, need_cols):
        """Distância euclidiana ponderada nos atributos S (escala padronizada).
        Aceita NaN no banco: usa os atributos co-observados e renormaliza pelo peso coberto;
        exige cobertura >= 50% do peso e o(s) alvo(s) observado(s) no candidato."""
        B = self.context_store_
        D = (B[:, S] - q[S]) / self.mb_.sd_[S]
        co = ~np.isnan(D)
        cover = (co * w).sum(axis=1)
        d2 = (np.where(co, D ** 2, 0.0) * w).sum(axis=1) / np.maximum(cover, 1e-12)
        ok = (cover >= 0.5 * w.sum()) & ~np.isnan(B[:, need_cols]).any(axis=1)
        d2[~ok] = np.inf
        return d2

    def _mb_retrieve(self, q, mask, k):
        names = self._get_col_names(self.n_features_in_)
        M = np.where(mask)[0]
        per_target = self.mb_per_target or self.mb_bank == "expanded"
        ev = {"targets": {}, "support": set(), "missing": M.tolist()}
        if not per_target:
            acc = np.zeros(self.n_features_in_)
            for m in M:
                S, w = self._mb_weights(m, mask)
                acc[S] += w / len(M)
                ev["targets"][names[m]] = [(names[j], float(x)) for j, x in zip(S, w)]
                ev["support"].update(int(j) for j in S)
            S = np.where(acc > 0)[0]
            w = acc[S] / acc[S].sum()
            d2 = self._mb_dist2(q, S, w, M)
            order = np.argsort(d2)[:k]
            order = order[np.isfinite(d2[order])]
            dist = np.sqrt(d2[order])
        else:
            ranked = []
            for m in M:
                S, w = self._mb_weights(m, mask)
                ev["targets"][names[m]] = [(names[j], float(x)) for j, x in zip(S, w)]
                ev["support"].update(int(j) for j in S)
                d2 = self._mb_dist2(q, S, w, [m])
                o = np.argsort(d2)
                ranked.append((o[np.isfinite(d2[o])][:k], d2))
                ev.setdefault("per_target", {})[int(m)] = ranked[-1][0].tolist()
            merged, dist, i = [], [], 0
            while len(merged) < k and any(i < len(o) for o, _ in ranked):
                for o, d2 in ranked:         # round-robin entre alvos, sem repetir linha
                    if i < len(o) and o[i] not in merged and len(merged) < k:
                        merged.append(int(o[i]))
                        dist.append(float(np.sqrt(d2[o[i]])))
                i += 1
            order, dist = np.array(merged, dtype=int), np.array(dist)
        ev["support"] = sorted(ev["support"])
        ev["neighbours"] = order.tolist()
        ev["distances"] = dist.tolist()
        if hasattr(self, "evidence_"):
            self.evidence_.append(ev)
        return order, dist

    @staticmethod
    def evidence_text(ev: dict, top: int = 5) -> str:
        """Evidência estrutural (fiel por construção) de uma linha, para relatório ou para
        ancorar o prompt de explicação."""
        parts = []
        for tgt, mem in ev["targets"].items():
            mem = sorted(mem, key=lambda t: -t[1])[:top]
            parts.append(f"{tgt} was imputed using its Markov blanket: "
                         + ", ".join(f"{n} (weight {w:.2f})" for n, w in mem))
        parts.append(f"retrieved training rows: {ev['neighbours']}")
        return "; ".join(parts)

    def explain_with_evidence(self, X_missing, X_imputed, row_indices=None) -> list[str]:
        """Explicação ancorada na evidência estrutural (só retrieval='markov_blanket').

        O prompt recebe: o registro e os vizinhos (restritos ao cobertor, se mb_restrict_prompt),
        os valores imputados e a EVIDÊNCIA ESTRUTURAL calculada (atributos do cobertor com pesos e
        linhas recuperadas), que é exatamente o que determinou a recuperação. A evidência de cada
        linha fica em self.explain_evidence_. Para as outras recuperações, cai no explain() original.
        """
        if not hasattr(self, "stats_"):
            self.stats_ = dict(llm_calls=0, prompt_chars=0, rows=0, missing_cells=0, fallback_cells=0,
                               parse_failures=0, llm_errors=0, mb_empty=0)
        if self.retrieval != "markov_blanket":
            return self.explain(X_missing, X_imputed, row_indices)
        Xm, Xi = self._to_numpy(X_missing), self._to_numpy(X_imputed)
        names = self._get_col_names(self.n_features_in_)
        k = min(self.n_neighbors, len(self.context_store_))
        if row_indices is None:
            row_indices = [i for i, r in enumerate(Xm) if np.isnan(r).any()]
        ds = "Unknown Dataset" if self.hide_dataset_name else self.dataset_name
        self.explain_evidence_, out = [], []
        for idx in row_indices:
            row, imp = Xm[idx], Xi[idx]
            mask = np.isnan(row)
            self.evidence_ = []
            nn_idx, _ = self._retrieve(row, mask, k)
            ev = self.evidence_[-1]
            keep = (np.array(sorted(set(ev["support"]) | set(np.where(mask)[0].tolist())), dtype=int)
                    if self.mb_restrict_prompt else np.arange(self.n_features_in_))
            nk = [names[j] for j in keep]
            record = _serialize_row(row[keep], nk, mask_nan=mask[keep])
            ctx = [_serialize_row(self.context_store_[i][keep], nk, mask_nan=np.isnan(self.context_store_[i][keep]))
                   for i in nn_idx]
            imputed = ", ".join(f"{names[j]}={imp[j]:.4f}" for j in np.where(mask)[0])
            ctx_block = "\n".join(f"  [{i+1}] {r}" for i, r in enumerate(ctx))
            prompt = f"""
    You are an expert data analyst specializing in the {ds} dataset.
    A missing-value imputation was carried out using Retrieval-Augmented Generation (RAG).
    Your task is to write a clear, concise explanation of WHY each imputed value was chosen.

    STRUCTURAL EVIDENCE (computed by the method, not by you):
      {self.evidence_text(ev)}
    The Markov blanket of a column is the set of observed columns that carry information about it;
    given them, the other columns are irrelevant. The weights are what the retrieval used.

    ORIGINAL RECORD (missing values omitted):
      {record}

    RETRIEVED SIMILAR RECORDS used as context:
    {ctx_block}

    IMPUTED VALUES:
      {imputed}

    Write a short paragraph (3-6 sentences) explaining each imputed value. Ground the explanation in the
    structural evidence and the retrieved records, and name the columns you rely on.
    If you rely on any column that is not in the structural evidence, say so explicitly.
    """
            out.append(self._call_llm(prompt))
            self.explain_evidence_.append(dict(row=int(idx), **ev))
        return out

    # ------------------------------------------------------------------
    # prompt
    # ------------------------------------------------------------------
    def _dependency_text(self, mask: np.ndarray, col_names: list[str]) -> str:
        if hasattr(self, "mb_"):
            lines = []
            O = np.where(~mask)[0]
            for m in np.where(mask)[0]:
                S, _ = self.mb_.target_weights(m, mask, self.mb_mass, self.mb_effective)
                if len(S) == 0:
                    lines.append(f"{col_names[m]} <- no conditional dependency")
                    continue
                B = self.mb_.conditional_coef(np.array([m]), O)[0][np.searchsorted(O, S)]
                keep = np.argsort(-np.abs(B))[: self.feature_graph_max_edges]
                lines.append(f"{col_names[m]} <- " + ", ".join(
                    f"{col_names[S[i]]} (beta={B[i]:+.2f})" for i in keep))
            return "; ".join(lines)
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
        restricted = self.mb_restrict_prompt and all("columns" in d for d in batch_data)
        if use_ctx and not self.feature_graph and not restricted:
            return _build_rag_prompt(ds, batch_data, col_names)   # prompt do método, sem mudanças

        if restricted:     # cabeçalho = união das colunas mostradas no lote, na ordem original
            shown = sorted(set().union(*[d["columns"] for d in batch_data]))
            col_names = [col_names[j] for j in shown]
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
        if restricted:
            steps += ("\n    Only the target columns and their Markov blanket (the observed columns that carry "
                      "information about them, estimated from the training data) are shown; all other columns "
                      "were removed on purpose. Base the imputation only on the columns shown.")
        if self.feature_graph:
            if hasattr(self, "mb_"):
                steps += ("\n    The FEATURE DEPENDENCIES list, for each missing column, its Markov blanket among "
                          "the observed columns: given these columns, the others carry no extra information. "
                          "beta is the standardized conditional regression coefficient. Use them.")
            else:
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
            evs = self.evidence_[-len(batch_rows):] if getattr(self, "evidence_", None) else [None] * len(batch_rows)
            for row, mask, nn_idx, ev in zip(batch_rows, batch_missing_masks, batch_neighbour_indices, evs):
                res = row.copy()
                if ev is not None and "per_target" in ev:      # média dos vizinhos de cada alvo
                    for m, idx in ev["per_target"].items():
                        v = np.nanmean(self.context_store_[idx, m]) if idx else np.nan
                        res[m] = v if np.isfinite(v) else self.train_mean_[m]
                    out.append(res)
                    continue
                ref = np.nanmean(self.context_store_[nn_idx], axis=0) if len(nn_idx) else self.train_mean_
                ref = np.where(np.isnan(ref), self.train_mean_, ref)
                res[mask] = ref[mask]
                out.append(res)
            return out

        batch_data = []
        evs = self.evidence_[-len(batch_rows):] if self.mb_restrict_prompt else [None] * len(batch_rows)
        if self.mb_restrict_prompt:
            assert len(evs) == len(batch_rows), "evidência fora de sincronia com o lote"
        for row, mask, nn_idx, ev in zip(batch_rows, batch_missing_masks, batch_neighbour_indices, evs):
            if ev is not None:
                keep = np.array(sorted(set(ev["support"]) | set(np.where(mask)[0].tolist())), dtype=int)
                names_k = [col_names[j] for j in keep]
                d = {
                    "missing_row_text": _serialize_row(row[keep], names_k, mask_nan=mask[keep]),
                    "context_rows": [_serialize_row(self.context_store_[i][keep], names_k,
                                                    mask_nan=np.isnan(self.context_store_[i][keep]))
                                     for i in nn_idx],
                    "missing_cols": [col_names[i] for i in np.where(mask)[0]],
                    "columns": keep.tolist(),
                }
            else:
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
                    nb = np.nanmean(self.context_store_[nn_idx][:, j]) if len(nn_idx) else np.nan
                    if self.fallback == "neighbour_mean" and np.isfinite(nb):
                        res[j] = nb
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

# Cobertor de Markov: cada linha muda um componente em relação à anterior
VARIANTS_MB = {
    "LLM+MarkovBlanketRAG": dict(retrieval="markov_blanket"),
    "LLM+MarkovBlanketRAG por alvo": dict(retrieval="markov_blanket", mb_per_target=True),
    "LLM+MarkovBlanketRAG+banco expandido": dict(retrieval="markov_blanket", mb_bank="expanded"),
    "LLM+MarkovBlanketRAG+banco expandido+MB no prompt": dict(retrieval="markov_blanket", mb_bank="expanded",
                                                              feature_graph=True),
    "LLM+MarkovBlanketRAG+banco expandido+cobertor 80%": dict(retrieval="markov_blanket", mb_bank="expanded",
                                                              mb_mass=0.8),
    "LLM+MarkovBlanketRAG+banco expandido+cobertor 80%+prompt restrito": dict(
        retrieval="markov_blanket", mb_bank="expanded", mb_mass=0.8, mb_restrict_prompt=True),
    # controle que separa "banco maior" de "métrica do cobertor"
    "LLM+CorrelationRAG+banco expandido": dict(retrieval="markov_blanket", mb_bank="expanded",
                                               mb_weighting="marginal"),
    "CorrelationRAG expandido-mean (sem LLM)": dict(retrieval="markov_blanket", mb_bank="expanded",
                                                    mb_weighting="marginal", generator="neighbour_mean"),
    "MarkovBlanketRAG-mean (sem LLM)": dict(retrieval="markov_blanket", generator="neighbour_mean"),
    "MarkovBlanketRAG por alvo-mean (sem LLM)": dict(retrieval="markov_blanket", mb_per_target=True,
                                                     generator="neighbour_mean"),
    "MarkovBlanketRAG expandido-mean (sem LLM)": dict(retrieval="markov_blanket", mb_bank="expanded",
                                                      generator="neighbour_mean"),
}

# ---------------------------------------------------------------------------
# Grupos do paper (Seção "Method"). O método final é TRAXI-MB.
# ---------------------------------------------------------------------------
_MB = dict(retrieval="markov_blanket")
TRAXI_MB = dict(_MB, mb_bank="expanded", mb_mass=0.8, mb_restrict_prompt=True)

# Bloco 1: tabela principal (todas as bases, MAR/MNAR, 5/10/20%)
VARIANTS_PAPER_MAIN = {
    "LLM": dict(retrieval="none"),
    "LLM+RandomRAG": dict(retrieval="random"),
    "LLM+EuclideanRAG": dict(retrieval="euclidean"),
    "LLM+CorrelationRAG": dict(retrieval="correlation"),          # TRAXI original
    "TRAXI-MB": TRAXI_MB,
    "TrainMean (sem LLM)": dict(retrieval="none", generator="neighbour_mean"),
    "CorrelationRAG-mean (sem LLM)": dict(retrieval="correlation", generator="neighbour_mean"),
    "TRAXI-MB-mean (sem LLM)": dict(_MB, mb_bank="expanded", mb_mass=0.8, generator="neighbour_mean"),
}

# Bloco 2: decomposição cumulativa (cada linha acrescenta UM componente à anterior)
# LLM+CorrelationRAG -> C1 -> C2 -> C3 -> C4 -> TRAXI-MB (= C4 + prompt restrito)
VARIANTS_PAPER_COMPONENTS = {
    "LLM+CorrelationRAG": dict(retrieval="correlation"),
    "C1 +pesos do cobertor": dict(_MB),
    "C2 +ranking por alvo": dict(_MB, mb_per_target=True),
    "C3 +banco por alvo": dict(_MB, mb_bank="expanded"),
    "C4 +cobertor rho=0.8": dict(_MB, mb_bank="expanded", mb_mass=0.8),
    "TRAXI-MB": TRAXI_MB,
    # controles fatoriais: correlação marginal com os mesmos ranking/banco
    "F1 correlação+ranking por alvo": dict(_MB, mb_weighting="marginal", mb_per_target=True),
    "F2 correlação+banco por alvo": dict(_MB, mb_weighting="marginal", mb_bank="expanded"),
    # componente da Eq. 3
    "TRAXI-MB sem cobertor efetivo": dict(TRAXI_MB, mb_effective=False),
    # mesmos componentes sem LLM (custo zero; rode em todas as bases)
    "C1-mean (sem LLM)": dict(_MB, generator="neighbour_mean"),
    "C2-mean (sem LLM)": dict(_MB, mb_per_target=True, generator="neighbour_mean"),
    "C3-mean (sem LLM)": dict(_MB, mb_bank="expanded", generator="neighbour_mean"),
    "C4-mean (sem LLM)": dict(_MB, mb_bank="expanded", mb_mass=0.8, generator="neighbour_mean"),
    "F2-mean (sem LLM)": dict(_MB, mb_weighting="marginal", mb_bank="expanded", generator="neighbour_mean"),
    "sem cobertor efetivo-mean (sem LLM)": dict(_MB, mb_bank="expanded", mb_mass=0.8, mb_effective=False,
                                                generator="neighbour_mean"),
}

# Apêndice: sensibilidade e origem do ganho
VARIANTS_PAPER_APPENDIX = {
    "TRAXI-MB": TRAXI_MB,
    "TRAXI-MB rho=1.0": dict(TRAXI_MB, mb_mass=1.0),
    "TRAXI-MB rho=0.9": dict(TRAXI_MB, mb_mass=0.9),
    "TRAXI-MB k=3": dict(TRAXI_MB, n_neighbors=3),
    "TRAXI-MB k=5": dict(TRAXI_MB, n_neighbors=5),
    "TRAXI-MB anônimo": dict(TRAXI_MB, anonymize_features=True, hide_dataset_name=True),
    "LLM anônimo": dict(retrieval="none", anonymize_features=True, hide_dataset_name=True),
}

GROUPS = {"paper_main": VARIANTS_PAPER_MAIN, "paper_componentes": VARIANTS_PAPER_COMPONENTS,
          "paper_apendice": VARIANTS_PAPER_APPENDIX,
          "p1": VARIANTS_P1, "mb": VARIANTS_MB, "controle": VARIANTS_CONTROL, "grafo": VARIANTS_GRAPH, "p2": VARIANTS_P2}
FULL_METHOD = "TRAXI-MB"          # referência dos testes de Wilcoxon