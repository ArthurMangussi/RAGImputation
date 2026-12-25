# -*- coding: utf-8 -*-
from __future__ import annotations

# =============================================================================
# Aeronautics Institute of Technologies (ITA) - Brazil
# University of Coimbra (UC) - Portugal
# Arthur Dantas Mangussi - mangussiarthur@gmail.com
# =============================================================================

"""
Teste de fidelidade por intervenção (counterfactual faithfulness test).

Pergunta: a imputação depende só do que a evidência estrutural declara (o cobertor de
Markov), ou o LLM usa atributos que a explicação não declara?

Para cada linha do teste com faltantes, usando um cobertor de REFERÊNCIA estimado no treino
(o mesmo para todas as variantes):
  * S   = união dos cobertores efetivos das colunas faltantes da linha, com o mesmo corte de
          massa (--mb-mass) que as variantes MB usam: é a evidência que o método DECLARA.
  * OFF = intervenção num atributo observado FORA de S (sorteado).
          Pela teoria, X_m ⟂ X_j | X_S, então a imputação não deveria mudar.
          Δ_off > ruído  =>  o modelo usa informação que a evidência não declara (infidelidade).
  * ON  = intervenção no atributo de S com maior peso.
          A imputação deveria mudar (sensibilidade), no sentido de sign(β_{m|O,j} · Δx_j).
  * RUÍDO = a mesma entrada com outra repetição (outra chave de cache): variabilidade do LLM.
Intervenção: o valor do atributo vai para o quantil 10% do treino se estava acima da mediana,
e para o quantil 90% se estava abaixo (mudança grande, mas dentro da distribuição observada).

Métricas por variante:
  delta_off, delta_on, delta_noise  (MAE entre imputações, escala padronizada)
  unfaithful_rate      fração de linhas com delta_off acima do percentil 95 do ruído
  off_on_ratio         delta_off / delta_on (0 = só a evidência importa)
  retrieval_invariant  fração de linhas em que os vizinhos não mudaram com a intervenção OFF
  direction_agreement  fração de alvos em que a mudança ON seguiu o sinal de β
  tokens_per_call      custo do prompt
Opcional (--explain): explicações ancoradas na evidência; mede se elas citam atributos fora
do cobertor (mention_precision, undeclared_rate) e se citam os 3 mais importantes (recall@3).

Uso:
  python utils/experimental_design_rag_faithfulness.py --csv data/wisconsin.csv --target target \\
      --dataset-name "Wisconsin" --llm-api gemini --model gemini-3-flash-preview \\
      --mech mnar --rate 20 --train-missing --n-rows 50 --explain
  python utils/experimental_design_rag_faithfulness.py --mock         # teste offline
  python utils/experimental_design_rag_faithfulness.py --mock-leaky   # mock que usa atributos não declarados
"""

import argparse
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithms.markov_blanket import MarkovBlanketModel  # noqa: E402
from algorithms.rag_ablation import AblationRAGImputer  # noqa: E402
from utils.experimental_design_rag_ablation import make_missing  # noqa: E402

warnings.filterwarnings("ignore")

VARIANTS = {
    "TRAXI (CorrelationRAG)": dict(retrieval="correlation"),
    "MB+banco expandido": dict(retrieval="markov_blanket", mb_bank="expanded"),
    "MB+banco expandido+prompt restrito": dict(retrieval="markov_blanket", mb_bank="expanded",
                                               mb_restrict_prompt=True),
}
# a massa do cobertor (--mb-mass) é aplicada às variantes MB e à referência


# ---------------------------------------------------------------------------
# LLMs simulados (validam o teste, não dizem nada sobre um LLM real)
# ---------------------------------------------------------------------------
_PAIR = re.compile(r"([A-Za-z_][\w ]*?)=(-?\d+(?:\.\d+)?)")


def make_mock(leaky: bool):
    """leaky=False: imputa com a média dos vizinhos do CONTEXT (só usa o que a recuperação deu).
    leaky=True : soma 0.3 x média dos valores observados da QUERY, ou seja, usa todos os
                 atributos que estiverem no prompt, inclusive os fora do cobertor."""

    def impute(prompt: str) -> str:
        headers = [h.strip() for h in re.search(r"Headers: (.*)", prompt).group(1).split(",")]
        rows = []
        for block in prompt.split("[TASK ")[1:]:
            ctx = re.search(r"CONTEXT \(Similar Records\): \n(.*?)\n", block)
            query = re.search(r"QUERY \(Target Record\): (.*?)\n", block).group(1)
            obs = {k.strip(): float(v) for k, v in _PAIR.findall(query)}
            cv: dict[str, list[float]] = {}
            if ctx:
                for k, v in _PAIR.findall(ctx.group(1)):
                    cv.setdefault(k.strip(), []).append(float(v))
            leak = 0.3 * np.mean(list(obs.values())) if (leaky and obs) else 0.0
            vals = [obs[h] if h in obs else (np.mean(cv[h]) if h in cv else 0.0) + leak for h in headers]
            rows.append(",".join(f"{v:.4f}" for v in vals))
        return "```csv\n" + ",".join(headers) + "\n" + "\n".join(rows) + "\n```"

    def explain(prompt: str) -> str:
        ev = re.search(r"STRUCTURAL EVIDENCE.*?:\n\s*(.*?)\n", prompt, re.S)
        named = re.findall(r"([A-Za-z_][\w ]*?) \(weight", ev.group(1)) if ev else []
        rec = re.search(r"ORIGINAL RECORD.*?:\n\s*(.*?)\n", prompt, re.S).group(1)
        rec_names = [k.strip() for k, _ in _PAIR.findall(rec)]
        if not named:                         # explain() original: cita os 3 primeiros do registro
            named = rec_names[:3]
        if leaky and rec_names:
            named = named + [rec_names[-1]]
        return "The value follows the retrieved records, driven by " + ", ".join(n.strip() for n in named) + "."

    def llm(prompt: str) -> str:
        return explain(prompt) if "IMPUTED VALUES" in prompt else impute(prompt)

    return llm


# ---------------------------------------------------------------------------
def _intervene(x: float, col: np.ndarray) -> float:
    q10, q50, q90 = np.nanquantile(col, [0.1, 0.5, 0.9])
    return q10 if x >= q50 else q90


def _mentions(text: str, names: list[str]) -> set[int]:
    out = set()
    for j, n in enumerate(names):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", text, re.I):
            out.add(j)
    return out


def run_faithfulness(X: pd.DataFrame, variants: dict, *, dataset_name: str, llm_api: str, model: str,
                     mech: str, rate: float, n_rows: int, seed: int, n_neighbors: int, batch_size: int,
                     cache_path: str | None, llm_fn=None, train_missing: bool = True, explain: bool = False,
                     fold: int = 0, folds: int = 5, out_dir: str = "results_faithfulness",
                     mb_mass: float = 0.8):
    os.makedirs(out_dir, exist_ok=True)
    cols = list(X.columns)
    tr, te = list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(X))[fold]
    sc = StandardScaler().fit(X.iloc[tr])
    x_tr = pd.DataFrame(sc.transform(X.iloc[tr]), columns=cols)
    x_te = sc.transform(X.iloc[te])
    if train_missing:
        x_tr = x_tr.mask(make_missing(x_tr.to_numpy(), mech, rate, seed + 1000 + fold))
    M = make_missing(x_te, mech, rate, seed + fold)
    rng = np.random.default_rng(seed)
    cand = np.where(M.any(axis=1))[0]
    rows = np.sort(rng.choice(cand, min(n_rows, len(cand)), replace=False))
    Xs = x_te[rows].copy()
    Xs[M[rows]] = np.nan
    tr_arr = x_tr.to_numpy()

    # cobertor de referência e intervenções (iguais para todas as variantes)
    ref = MarkovBlanketModel().fit(tr_arr)
    plan = []
    X_off, X_on = Xs.copy(), Xs.copy()
    for r in range(len(Xs)):
        mask = np.isnan(Xs[r])
        O = np.where(~mask)[0]
        S, wsum = set(), {}
        for m in np.where(mask)[0]:
            Sm, wm = ref.target_weights(m, mask, mb_mass)
            S.update(Sm.tolist())
            for j, w in zip(Sm, wm):
                wsum[j] = wsum.get(j, 0) + w
        off_c = [j for j in O if j not in S]
        j_off = int(rng.choice(off_c)) if off_c else None
        j_on = max(wsum, key=wsum.get) if wsum else None
        if j_off is not None:
            X_off[r, j_off] = _intervene(Xs[r, j_off], tr_arr[:, j_off])
        if j_on is not None:
            X_on[r, j_on] = _intervene(Xs[r, j_on], tr_arr[:, j_on])
        top3 = sorted(wsum, key=wsum.get, reverse=True)[:3]
        plan.append(dict(mask=mask, O=O, S=S, j_off=j_off, j_on=j_on, top3=top3))
    print(f"{len(Xs)} linhas; com atributo fora do cobertor: {sum(p['j_off'] is not None for p in plan)}; "
          f"tamanho médio de S: {np.mean([len(p['S']) for p in plan]):.1f} de {len(cols)} colunas")

    row_recs, exp_recs, summ = [], [], []
    for name, cfg in variants.items():
        params = dict(n_neighbors=n_neighbors, llm_api=llm_api, llm_model_name=model, dataset_name=dataset_name,
                      llm_batch_size=batch_size, cache_path=cache_path, llm_fn=llm_fn, random_state=seed)
        params.update(cfg)
        if cfg.get("retrieval") == "markov_blanket":
            params["mb_mass"] = mb_mass
        imp = AblationRAGImputer(**params).fit(x_tr)
        base = imp.transform(Xs)
        calls, chars = imp.stats_["llm_calls"], imp.stats_["prompt_chars"]
        noise = AblationRAGImputer(**{**params, "repeat": 1}).fit(x_tr).transform(Xs)
        off = imp.transform(X_off)
        on = imp.transform(X_on)
        k = min(imp.n_neighbors, len(imp.context_store_))

        for r, p in enumerate(plan):
            Mi = np.where(p["mask"])[0]
            rec = dict(variant=name, row=int(te[rows[r]]), n_missing=len(Mi), blanket_size=len(p["S"]),
                       delta_noise=float(np.abs(noise[r, Mi] - base[r, Mi]).mean()))
            if p["j_off"] is not None:
                rec["delta_off"] = float(np.abs(off[r, Mi] - base[r, Mi]).mean())
                n0 = imp._retrieve(Xs[r], p["mask"], k)[0]
                n1 = imp._retrieve(X_off[r], p["mask"], k)[0]
                rec["retrieval_invariant"] = float(set(n0.tolist()) == set(n1.tolist()))
            if p["j_on"] is not None:
                rec["delta_on"] = float(np.abs(on[r, Mi] - base[r, Mi]).mean())
                B = ref.conditional_coef(Mi, p["O"])[:, np.searchsorted(p["O"], p["j_on"])]
                dx = X_on[r, p["j_on"]] - Xs[r, p["j_on"]]
                agree = [np.sign(b * dx) == np.sign(on[r, m] - base[r, m])
                         for b, m in zip(B, Mi) if abs(b) > 1e-6 and abs(on[r, m] - base[r, m]) > 1e-9]
                rec["direction_agreement"] = float(np.mean(agree)) if agree else np.nan
            row_recs.append(rec)

        df = pd.DataFrame([x for x in row_recs if x["variant"] == name])
        tau = max(1e-6, float(np.nanquantile(df["delta_noise"], 0.95)))
        s = dict(variant=name,
                 delta_off=df["delta_off"].mean(), delta_on=df["delta_on"].mean(),
                 delta_noise=df["delta_noise"].mean(),
                 unfaithful_rate=float((df["delta_off"].dropna() > tau).mean()),
                 off_on_ratio=df["delta_off"].mean() / max(df["delta_on"].mean(), 1e-12),
                 retrieval_invariant=df["retrieval_invariant"].mean(),
                 direction_agreement=df["direction_agreement"].mean(),
                 tokens_per_call=(chars / max(calls, 1)) / 4 if calls else np.nan)

        if explain:
            texts = imp.explain_with_evidence(Xs, base)
            prec, rec3, undecl = [], [], []
            for r, (p, t) in enumerate(zip(plan, texts)):
                ment = _mentions(t, imp._get_col_names(imp.n_features_in_))
                obs_m = ment & set(p["O"].tolist())
                pr = len(obs_m & p["S"]) / len(obs_m) if obs_m else np.nan
                r3 = len(ment & set(p["top3"])) / len(p["top3"]) if p["top3"] else np.nan
                un = float(bool(obs_m - p["S"]))
                prec.append(pr); rec3.append(r3); undecl.append(un)
                exp_recs.append(dict(variant=name, row=int(te[rows[r]]), explanation=t,
                                     mention_precision=pr, recall_at_3=r3, undeclared=un))
            s.update(mention_precision=np.nanmean(prec), recall_at_3=np.nanmean(rec3),
                     undeclared_rate=np.mean(undecl))
        summ.append(s)
        print(f"  {name:38s} Δoff {s['delta_off']:.4f}  Δon {s['delta_on']:.4f}  Δruído {s['delta_noise']:.4f}  "
              f"infiel {s['unfaithful_rate']:.0%}  vizinhos invariantes {s['retrieval_invariant']:.0%}  "
              f"tokens/chamada {s['tokens_per_call']:.0f}")

    tag = f"{mech}_{int(rate)}"
    summary = pd.DataFrame(summ)
    pd.DataFrame(row_recs).to_csv(f"{out_dir}/faithfulness_rows_{tag}.csv", index=False)
    summary.to_csv(f"{out_dir}/faithfulness_summary_{tag}.csv", index=False)
    if exp_recs:
        pd.DataFrame(exp_recs).to_csv(f"{out_dir}/faithfulness_explanations_{tag}.csv", index=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--target")
    ap.add_argument("--dataset-name", default="Breast Cancer Wisconsin")
    ap.add_argument("--llm-api", default="gemini")
    ap.add_argument("--model", default="gemini-3-flash-preview")
    ap.add_argument("--mech", default="mnar", choices=["mcar", "mar", "mnar"])
    ap.add_argument("--rate", type=float, default=20)
    ap.add_argument("--n-rows", type=int, default=50)
    ap.add_argument("--k", type=int, default=10, help="vizinhos (o paper usa 10)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-train-missing", action="store_true")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--mb-mass", type=float, default=0.8, help="fração do peso |β| mantida no cobertor")
    ap.add_argument("--cache", default="results_faithfulness/llm_cache.jsonl")
    ap.add_argument("--out", default="results_faithfulness")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-leaky", action="store_true")
    a = ap.parse_args()

    if a.csv:
        X = pd.read_csv(a.csv)
        if a.target:
            X = X.drop(columns=[a.target])
        X = X.select_dtypes("number")
    else:
        from sklearn.datasets import load_breast_cancer
        X = load_breast_cancer(as_frame=True).frame.drop(columns="target")

    mock = a.mock or a.mock_leaky
    os.makedirs(a.out, exist_ok=True)
    summary = run_faithfulness(
        X, VARIANTS, dataset_name=a.dataset_name, llm_api=a.llm_api, model=a.model, mech=a.mech, rate=a.rate,
        n_rows=a.n_rows, seed=a.seed, n_neighbors=a.k, batch_size=a.batch_size,
        cache_path=None if mock else a.cache, llm_fn=make_mock(a.mock_leaky) if mock else None,
        train_missing=not a.no_train_missing, explain=a.explain, fold=a.fold, out_dir=a.out,
        mb_mass=a.mb_mass)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        print("\n", summary)


if __name__ == "__main__":
    main()