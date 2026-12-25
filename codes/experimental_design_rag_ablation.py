# -*- coding: utf-8 -*-
from __future__ import annotations

# =============================================================================
# Aeronautics Institute of Technologies (ITA) - Brazil
# University of Coimbra (UC) - Portugal
# Arthur Dantas Mangussi - mangussiarthur@gmail.com
# =============================================================================

"""
Ablation do RAGImputer.

Protocolo (igual para todas as variantes, para que só o componente ablado mude):
  1. K folds estratificados por linha (KFold, seed fixa).
  2. Escala (StandardScaler, como no paper, ou MinMax) ajustada no treino e aplicada no teste.
     --train-missing gera faltantes também no treino (Seção 4.5 do paper).
  3. Faltantes gerados UMA vez por fold no teste (mesma máscara para todas as variantes).
  4. Opcional: subamostra fixa de linhas do teste (--max-rows) para controlar custo de API.
  5. Cada variante: fit(treino) -> transform(teste com NaN).
  6. Métricas só nas células mascaradas: MAE, RMSE (numéricas), acurácia (binárias, após
     arredondar), taxa de fallback, chamadas e caracteres de prompt.
  7. Testes: Wilcoxon pareado por linha (MAE da linha) do método completo contra cada
     variante, com correção de Holm; e diferença relativa ao [LLM] zero-shot.

Uso:
  python utils/experimental_design_rag_ablation.py --csv data/pima.csv --target Outcome \\
         --dataset-name "Pima Indians Diabetes" --llm-api gemini --model gemini-3-flash-preview \\
         --groups paper_main paper_componentes --mech mnar --rate 20 --folds 5 --train-missing

  python utils/experimental_design_rag_ablation.py --mock     # teste offline, sem API
"""

import argparse
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithms.rag_ablation import AblationRAGImputer, FULL_METHOD, GROUPS  # noqa: E402

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Geração de faltantes
# ---------------------------------------------------------------------------
def make_missing(X: np.ndarray, mech: str, rate: float, seed: int) -> np.ndarray:
    """Máscara de faltantes (True = faltante). Troque pelo seu mdatagen se quiser
    exatamente os mesmos mecanismos do artigo; o resto do protocolo não muda.

    mcar: uniforme.
    mar : a probabilidade de faltar em cada coluna cresce com o valor de outra coluna
          (sempre observada) escolhida ao acaso.
    mnar: a probabilidade cresce com o próprio valor (self-masking, quantil superior).
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    p = rate / 100.0
    if mech == "mcar":
        M = rng.random((n, d)) < p
    elif mech == "mar":
        M = np.zeros((n, d), bool)
        driver = rng.integers(d)
        z = (X[:, driver] - X[:, driver].mean()) / (X[:, driver].std() + 1e-9)
        prob = 1 / (1 + np.exp(-2 * z))
        prob = prob * p / prob.mean()
        for j in range(d):
            if j != driver:
                M[:, j] = rng.random(n) < np.clip(prob, 0, 1)
    elif mech == "mnar":
        M = np.zeros((n, d), bool)
        for j in range(d):
            thr = np.quantile(X[:, j], 1 - 2 * p)
            cand = X[:, j] >= thr
            M[:, j] = cand & (rng.random(n) < 0.5)
    else:
        raise ValueError(mech)
    # nenhuma linha totalmente faltante
    full = M.all(axis=1)
    M[full, rng.integers(d, size=full.sum())] = False
    return M


# ---------------------------------------------------------------------------
# LLM simulado (só para testar o encanamento sem API)
# ---------------------------------------------------------------------------
_PAIR = re.compile(r"([A-Za-z_][\w ]*?)=(-?\d+(?:\.\d+)?)")


def mock_llm(prompt: str) -> str:
    """Devolve a média dos valores dos vizinhos no CONTEXT (ou 0.5 se não houver).
    Não diz nada sobre a qualidade de um LLM real: serve para validar parse, fallback,
    métricas e a ordem dos vizinhos."""
    headers = [h.strip() for h in re.search(r"Headers: (.*)", prompt).group(1).split(",")]
    rows = []
    for block in prompt.split("[TASK ")[1:]:
        ctx = re.search(r"CONTEXT \(Similar Records\): \n(.*?)\n", block)
        query = re.search(r"QUERY \(Target Record\): (.*?)\n", block).group(1)
        obs = {k.strip(): float(v) for k, v in _PAIR.findall(query)}
        ctx_vals: dict[str, list[float]] = {}
        if ctx:
            for k, v in _PAIR.findall(ctx.group(1)):
                ctx_vals.setdefault(k.strip(), []).append(float(v))
        vals = [obs.get(h, np.mean(ctx_vals[h]) if h in ctx_vals else 0.5) for h in headers]
        rows.append(",".join(f"{v:.4f}" for v in vals))
    return "```csv\n" + ",".join(headers) + "\n" + "\n".join(rows) + "\n```"


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------
def evaluate(X_imp, X_true, M, bin_cols):
    num = M.copy()
    num[:, bin_cols] = False
    err = np.abs(X_imp - X_true)
    res = {
        "MAE": float(err[num].mean()) if num.any() else np.nan,
        "RMSE": float(np.sqrt((err[num] ** 2).mean())) if num.any() else np.nan,
    }
    if bin_cols:
        b = np.zeros_like(M)
        b[:, bin_cols] = M[:, bin_cols]
        # binárias: arredonda para o valor observado mais próximo da coluna
        hits = []
        for j in bin_cols:
            rows = M[:, j]
            if rows.any():
                lv = np.unique(X_true[:, j])
                pred = lv[np.abs(X_imp[rows, j][:, None] - lv[None, :]).argmin(axis=1)]
                hits.extend(pred == X_true[rows, j])
        res["ACC_bin"] = float(np.mean(hits)) if hits else np.nan
    row_err = np.where(num, err, np.nan)
    with np.errstate(invalid="ignore"):
        row_mae = np.nanmean(row_err, axis=1)
    return res, row_mae


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
def run_ablation(X: pd.DataFrame, variants: dict, *, dataset_name: str, llm_api: str, model: str,
                 mech: str, rate: float, folds: int, max_rows: int | None, seed: int,
                 n_neighbors: int, batch_size: int, cache_path: str | None, llm_fn=None,
                 repeats: int = 1, out_dir: str = "results_ablation", train_missing: bool = False,
                 scaler: str = "standard"):
    os.makedirs(out_dir, exist_ok=True)
    cols = list(X.columns)
    bin_cols = [j for j, c in enumerate(cols) if X[c].dropna().nunique() <= 2]
    fold_rows, row_rows = [], []

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(kf.split(X)):
        sc = (StandardScaler() if scaler == "standard" else MinMaxScaler()).fit(X.iloc[tr])
        x_tr = pd.DataFrame(sc.transform(X.iloc[tr]), columns=cols)
        x_te = sc.transform(X.iloc[te])
        if train_missing:   # como no paper (Seção 4.5): faltantes também no treino
            M_tr = make_missing(x_tr.to_numpy(), mech, rate, seed + 1000 + f)
            x_tr = x_tr.mask(M_tr)
        M = make_missing(x_te, mech, rate, seed + f)
        keep = np.where(M.any(axis=1))[0]
        if max_rows and len(keep) > max_rows:
            keep = np.sort(np.random.default_rng(seed + f).choice(keep, max_rows, replace=False))
        x_te, M = x_te[keep], M[keep]
        x_md = x_te.copy()
        x_md[M] = np.nan
        print(f"\n=== fold {f+1}/{folds}: treino {len(tr)}, teste {len(keep)} linhas, "
              f"{M.sum()} células faltantes ({mech} {rate}%)")

        for name, cfg in variants.items():
            for rep in range(repeats if cfg.get("generator", "llm") == "llm" else 1):
                params = dict(n_neighbors=n_neighbors, llm_api=llm_api, llm_model_name=model,
                              dataset_name=dataset_name, llm_batch_size=batch_size,
                              cache_path=cache_path, llm_fn=llm_fn, random_state=seed + f, repeat=rep)
                params.update(cfg)
                t0 = time.time()
                imp = AblationRAGImputer(**params).fit(x_tr)
                X_imp = imp.transform(x_md)
                assert np.allclose(X_imp[~M], x_te[~M]), f"{name}: valores observados foram alterados"
                metrics, row_mae = evaluate(X_imp, x_te, M, bin_cols)
                st = imp.stats_
                rec = dict(variant=name, fold=f, repeat=rep, **metrics,
                           fallback_rate=st["fallback_cells"] / max(st["missing_cells"], 1),
                           parse_failures=st["parse_failures"], llm_errors=st["llm_errors"],
                           llm_calls=st["llm_calls"], prompt_tokens_aprox=st["prompt_chars"] // 4,
                           seconds=round(time.time() - t0, 1))
                fold_rows.append(rec)
                for r, v in zip(keep, row_mae):
                    if not np.isnan(v):
                        row_rows.append(dict(variant=name, fold=f, repeat=rep, row=int(te[r]), row_MAE=v))
                print(f"  {name:34s} MAE {metrics['MAE']:.4f}  RMSE {metrics['RMSE']:.4f}"
                      + (f"  ACC {metrics['ACC_bin']:.3f}" if "ACC_bin" in metrics else "")
                      + f"  fallback {rec['fallback_rate']:.1%}  calls {st['llm_calls']}  {rec['seconds']}s")

    folds_df = pd.DataFrame(fold_rows)
    rows_df = pd.DataFrame(row_rows)
    summary = summarize(folds_df, rows_df, list(variants))
    tag = f"{mech}_{int(rate)}"
    folds_df.to_csv(f"{out_dir}/ablation_folds_{tag}.csv", index=False)
    rows_df.to_csv(f"{out_dir}/ablation_rows_{tag}.csv", index=False)
    summary.to_csv(f"{out_dir}/ablation_summary_{tag}.csv", index=False)
    return folds_df, rows_df, summary


def summarize(folds_df: pd.DataFrame, rows_df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    agg = folds_df.groupby("variant").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        fallback_rate=("fallback_rate", "mean"), llm_calls=("llm_calls", "sum"),
        prompt_tokens_aprox=("prompt_tokens_aprox", "sum"))
    if "ACC_bin" in folds_df:
        agg["ACC_bin_mean"] = folds_df.groupby("variant")["ACC_bin"].mean()
    agg = agg.reindex([v for v in order if v in agg.index])

    if "LLM" in agg.index:
        agg["dMAE_vs_LLM_%"] = 100 * (agg["MAE_mean"] - agg.loc["LLM", "MAE_mean"]) / agg.loc["LLM", "MAE_mean"]
    if FULL_METHOD in agg.index:
        ref = agg.loc[FULL_METHOD, "MAE_mean"]
        agg[f"dMAE_vs_{FULL_METHOD}_%"] = 100 * (agg["MAE_mean"] - ref) / ref

    # Wilcoxon pareado por linha (média sobre repetições), método completo vs cada variante
    pvals, med = {}, {}
    if FULL_METHOD in agg.index and len(rows_df):
        piv = rows_df.groupby(["variant", "fold", "row"])["row_MAE"].mean().unstack("variant")
        for v in agg.index:
            if v == FULL_METHOD:
                continue
            pair = piv[[FULL_METHOD, v]].dropna()
            diff = pair[FULL_METHOD] - pair[v]
            med[v] = float(diff.median())
            pvals[v] = float(wilcoxon(pair[FULL_METHOD], pair[v]).pvalue) if (diff != 0).any() else 1.0
        adj = holm(pvals)
        agg["median_dRowMAE_full_minus_v"] = pd.Series(med)
        agg["p_wilcoxon_holm"] = pd.Series(adj)
    return agg.reset_index()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--target", help="coluna alvo a remover antes da imputação")
    ap.add_argument("--dataset-name", default="Diabetes")
    ap.add_argument("--llm-api", default="gemini")
    ap.add_argument("--model", default="gemini-3-flash-preview")
    ap.add_argument("--groups", nargs="+", default=["paper_main"], choices=list(GROUPS))
    ap.add_argument("--mech", default="mcar", choices=["mcar", "mar", "mnar"])
    ap.add_argument("--rate", type=float, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=100)
    ap.add_argument("--k", type=int, default=10, help="vizinhos (o paper usa 10)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1, help="repetições das variantes com LLM")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", default="results_ablation/llm_cache.jsonl")
    ap.add_argument("--out", default="results_ablation")
    ap.add_argument("--mock", action="store_true", help="LLM simulado, sem API (teste)")
    ap.add_argument("--train-missing", action="store_true", help="faltantes também no treino")
    ap.add_argument("--scaler", default="standard", choices=["standard", "minmax"])
    a = ap.parse_args()

    if a.csv:
        X = pd.read_csv(a.csv)
        if a.target:
            X = X.drop(columns=[a.target])
        X = X.select_dtypes("number")
    else:
        from sklearn.datasets import load_diabetes
        X = load_diabetes(as_frame=True).frame.drop(columns="target")

    variants = {}
    for g in a.groups:
        variants.update(GROUPS[g])
    if FULL_METHOD not in variants:          # garante a referência dos testes
        variants[FULL_METHOD] = GROUPS["paper_main"][FULL_METHOD]

    os.makedirs(a.out, exist_ok=True)
    _, _, summary = run_ablation(
        X, variants, dataset_name=a.dataset_name, llm_api=a.llm_api, model=a.model, mech=a.mech,
        rate=a.rate, folds=a.folds, max_rows=a.max_rows, seed=a.seed, n_neighbors=a.k,
        batch_size=a.batch_size, cache_path=None if a.mock else a.cache,
        llm_fn=mock_llm if a.mock else None, repeats=a.repeats, out_dir=a.out,
        train_missing=a.train_missing, scaler=a.scaler)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print("\n", summary)


if __name__ == "__main__":
    main()