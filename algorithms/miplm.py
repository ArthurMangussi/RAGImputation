# -*- coding: utf-8 -*
"""
MIPLM - Missing value Imputation via Pre-trained Language Models with
Trainable Prompt and Retrieval Augmentation.

Adaptado do repositório oficial (https://github.com/xianghuang2/MIPLM) para a
interface fit/transform usada em ModelsImputation. A lógica do método é a do
script original (models/model.py, models/model_train.py, models/loss_function.py,
uti/data_loader.py, uti/util.py, fields.py):

  * cada linha vira texto "attribute <col> value <v> ...";
  * as palavras "attribute" e "value" são substituídas por embeddings de prompt
    treináveis (P-tuning, lr 10x);
  * durante o treino, células observadas das colunas a imputar são mascaradas
    ([MASK], sem atenção) e o BERT + decoder MLP aprende a reconstruí-las a
    partir do token [CLS] (MSE para numéricas, CrossEntropy + 0.1 para
    categóricas);
  * opcionalmente (use_retrieval=True), as k linhas completas mais próximas
    (Annoy sobre o [CLS] de um BERT congelado) entram como candidatos
    "candidate <valor>" no fim da sequência.

Todas as alterações em relação ao código original estão listadas em
MIPLM_ALTERACOES.md; as que tocam trechos específicos estão marcadas com
"[ALTERAÇÃO n]" neste arquivo, com a mesma numeração.
"""

__author__ = "Adaptado de xianghuang2/MIPLM"

import copy
import logging
import math
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42):
    """Igual a uti/util.py::seed_everything."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _default_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Codificação das colunas (fields.py original)
# ---------------------------------------------------------------------------
class NumericalField:
    """fields.py::NumericalField, apenas 'min_max' e 'mean_std' (saída de 1 dimensão).

    [ALTERAÇÃO 5] estatísticas calculadas só nos valores observados do treino
    (o original ajustava em ori_data, o dado completo, antes de inserir os NaN).
    [ALTERAÇÃO 6] proteção contra coluna constante (divisão por zero).
    """

    data_type = "Numerical Data"

    def __init__(self, model: str = "min_max"):
        if model not in ("min_max", "mean_std"):
            raise ValueError("numeric_encoding deve ser 'min_max' ou 'mean_std'")
        self.model_name = model

    def learn(self, data: np.ndarray):
        data = data[~np.isnan(data)]
        if self.model_name == "min_max":
            self.Min = float(np.min(data))
            self.Max = float(np.max(data))
            rng = self.Max - self.Min
            self.K = 1.0 / rng if rng > 0 else 1.0
        else:
            self.mu = float(np.mean(data))
            sd = float(np.std(data))
            self.sigma = sd if sd > 0 else 1.0
        return self

    def convert(self, data: np.ndarray) -> np.ndarray:
        if self.model_name == "min_max":
            return (self.K * (data - self.Min)).reshape(-1, 1)
        return ((data - self.mu) / self.sigma).reshape(-1, 1)

    def reverse(self, features: np.ndarray) -> np.ndarray:
        features = features.reshape(-1)
        if self.model_name == "min_max":
            return features / self.K + self.Min
        return features * self.sigma + self.mu

    def dim(self):
        return 1


class CategoricalField:
    """fields.py::CategoricalField com method='one-hot', noise=None.

    [ALTERAÇÃO 7] o original passava pelo OrdinalEncoder e depois por este
    dicionário (dois mapeamentos encadeados). Aqui o dicionário é aplicado
    direto sobre os valores observados - resultado idêntico.
    """

    data_type = "Categorical Data"

    def learn(self, data: np.ndarray):
        vals = [v for v in data if not pd.isna(v)]
        self.categories = sorted(set(vals), key=lambda x: (str(type(x)), x))
        self.dict = {v: i for i, v in enumerate(self.categories)}
        return self

    def convert(self, data: np.ndarray) -> np.ndarray:
        out = np.zeros((len(data), len(self.dict)), dtype=np.float32)
        for r, v in enumerate(data):
            if not pd.isna(v) and v in self.dict:
                out[r, self.dict[v]] = 1.0
        return out

    def reverse(self, features: np.ndarray) -> np.ndarray:
        idx = np.argmax(features, axis=1)
        return np.asarray([self.categories[i] for i in idx], dtype=object)

    def dim(self):
        return len(self.dict)


# ---------------------------------------------------------------------------
# Modelo (models/model.py::Bert_fill_model)
# ---------------------------------------------------------------------------
class BertFillModel(nn.Module):
    def __init__(self, bert_encoder, frozen_bert, encoder_dim, hidden_dim, output_dim,
                 fields, n_prompt_tokens, use_prompt):
        super().__init__()
        self.encoder = bert_encoder            # BERT treinável (fine-tuning completo)
        self.frozen = frozen_bert              # "only_encoder_BERT" do original
        for p in self.frozen.parameters():     # [ALTERAÇÃO 12] congelado explicitamente
            p.requires_grad_(False)
        self.decoder = nn.ModuleList([
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
        ])
        # Embeddings de prompt treináveis (init N(0,1), igual ao torch.nn.Embedding original)
        self.prompt_embeddings = nn.Embedding(max(n_prompt_tokens, 1), encoder_dim) if use_prompt else None
        self.fields = fields
        # [ALTERAÇÃO 13] removidos self.mlp, query/key/value_linear, sigmoid e softmax:
        # eram criados mas nunca usados no forward.

    def forward(self, input_ids, attention_mask, token_type_ids, prompt_idx):
        with torch.no_grad():
            input_embeddings = self.frozen.embeddings.word_embeddings(input_ids)
        if self.prompt_embeddings is not None:
            # [ALTERAÇÃO 14] substituição vetorizada (o original usava dois laços
            # Python por lote x posição). Mesmo resultado.
            pmask = (prompt_idx >= 0).unsqueeze(-1)
            rep = self.prompt_embeddings(prompt_idx.clamp(min=0))
            input_embeddings = torch.where(pmask, rep, input_embeddings)
        outputs = self.encoder(inputs_embeds=input_embeddings, attention_mask=attention_mask,
                               token_type_ids=token_type_ids)
        decoder_code = outputs.last_hidden_state[:, 0, :]
        for layer in self.decoder:
            decoder_code = layer(decoder_code)
        return decoder_code

    @torch.no_grad()
    def cls_embedding(self, input_ids, attention_mask):
        """[CLS] do BERT congelado (usado no índice e na consulta do Annoy)."""
        out = self.frozen(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]


# ---------------------------------------------------------------------------
# Imputador fit / transform
# ---------------------------------------------------------------------------
class MIPLMImputer:
    """
    Parâmetros
    ----------
    model_name_or_path : str
        Checkpoint BERT do Hugging Face ou pasta local. O original usava a pasta
        local 'bertt' (README: "download LLM and add path"). Padrão: bert-base-uncased.
    categorical_columns : list[str | int] | None
        Colunas categóricas (nomes ou índices). Nomes que não existem em X
        (p.ex. "target") são ignorados. As demais são numéricas.
    impute_columns : list[str | int] | None
        Colunas que o decoder reconstrói ("miss_column" do param.json).
        Padrão: todas.
    feature_names : list[str] | None
        Nomes usados no texto "attribute <nome> value ...". Padrão: colunas do
        DataFrame (ou x0, x1, ... para ndarray).
    epochs, batch_size, learning_rate, adam_epsilon
        Padrões do original: 50, 8, 5e-5, 1e-8.
    prompt_tuning : bool
        True = configuração padrão do main.py (finetune_all=True): embeddings de
        prompt treinados com lr*10.
    use_retrieval : bool
        True = use_annoy do original (vizinhos via Annoy). Padrão False, como no
        main.py e no README.
    annoy_k, annoy_trees, annoy_metric
        k vizinhos (main.py usava 5), número de árvores (20) e métrica ('angular').
    hidden_dim : int
        Camada oculta do decoder. O original sorteava em [32, 64, 128, 256, 512]
        com seed 42, o que dá 32.
    max_input_len : int
        Tamanho da sequência. Original: 200. Se alguma linha não couber, é
        aumentado automaticamente até 512.
    float_precision : int | None
        Algarismos significativos dos números no texto. None = str(v), como no original.
    numeric_encoding : 'min_max' | 'mean_std'
    eval_every : int
        Avalia a cada N épocas e guarda o melhor estado (original: 10).
    seed, device, verbose
    """

    def __init__(self, model_name_or_path: str = "bert-base-uncased",
                 categorical_columns=None, impute_columns=None, feature_names=None,
                 epochs: int = 50, batch_size: int = 8, learning_rate: float = 5e-5,
                 adam_epsilon: float = 1e-8, prompt_tuning: bool = True,
                 use_retrieval: bool = False, annoy_k: int = 5, annoy_trees: int = 20,
                 annoy_metric: str = "angular", hidden_dim: int = 32,
                 max_input_len: int = 200, float_precision: int | None = 4,
                 numeric_encoding: str = "min_max", eval_every: int = 10,
                 seed: int = 42, device: str | None = None, verbose: bool = True):
        self.model_name_or_path = model_name_or_path
        self.categorical_columns = categorical_columns
        self.impute_columns = impute_columns
        self.feature_names = feature_names
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.adam_epsilon = adam_epsilon
        self.prompt_tuning = prompt_tuning
        self.use_retrieval = use_retrieval
        self.annoy_k = annoy_k
        self.annoy_trees = annoy_trees
        self.annoy_metric = annoy_metric
        self.hidden_dim = hidden_dim
        self.max_input_len = max_input_len
        self.float_precision = float_precision
        self.numeric_encoding = numeric_encoding
        self.eval_every = eval_every
        self.seed = seed
        self.device = device or _default_device()
        self.verbose = verbose

    # ------------------------------------------------------------------ util
    def _log(self, msg):
        if self.verbose:
            logger.info(msg)
            print(f"[MIPLM] {msg}")

    def _to_frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.reset_index(drop=True)
            if hasattr(self, "columns_") and list(df.columns) != self.columns_:
                if df.shape[1] != len(self.columns_):
                    raise ValueError(f"X tem {df.shape[1]} colunas; o fit viu {len(self.columns_)}.")
                df.columns = self.columns_
            return df
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X deve ser 2D")
        cols = getattr(self, "columns_", None) or [f"x{i}" for i in range(X.shape[1])]
        if X.shape[1] != len(cols):
            raise ValueError(f"X tem {X.shape[1]} colunas; o fit viu {len(cols)}.")
        return pd.DataFrame(X, columns=cols)

    def _resolve_cols(self, spec, columns):
        if spec is None:
            return None
        out = []
        for c in spec:
            if isinstance(c, (int, np.integer)) and not (c in columns):
                if 0 <= int(c) < len(columns):
                    out.append(int(c))
            elif c in columns:
                out.append(columns.index(c))
        return sorted(set(out))

    def _fmt(self, v) -> str:
        """[ALTERAÇÃO 9] formatação dos números no texto (o original usava str(v))."""
        try:
            if pd.isna(v):
                return ""
        except (TypeError, ValueError):
            pass
        if self.float_precision is None:
            return str(v)
        if isinstance(v, (float, np.floating)):
            if float(v).is_integer():
                return str(int(v))
            return f"{float(v):.{self.float_precision}g}"
        return str(v)

    def _value_ids(self, s: str):
        ids = self._tok_cache.get(s)
        if ids is None:
            ids = self.tokenizer_.encode(s, add_special_tokens=False) if s else []
            self._tok_cache[s] = ids
        return ids

    # -------------------------------------------------- serialização (data_loader)
    def _build_sequence(self, row_txt, mask_cols, cand=None):
        """Reproduz TrainDataSet/TestDataSet.__getitem__ (+ update_input se houver candidatos).

        row_txt   : lista de strings (''=ausente)
        mask_cols : colunas mostradas como [MASK] (attention 0)
        cand      : dict {col: [str_vizinho_1, ..., str_vizinho_k]} ou None
        Retorna (input_ids, attention_mask, prompt_idx) sem padding.
        """
        tok = self.tokenizer_
        use_p = self.prompt_tuning
        ids, att, pidx = [tok.cls_token_id], [1], [-1]
        p = 0
        for i in range(self.n_cols_):
            for t in self._begin_ids:
                ids.append(t); att.append(1); pidx.append(p if use_p else -1); p += 1
            for t in self._attr_ids[i]:
                ids.append(t); att.append(1); pidx.append(-1)
            for t in self._end_ids:
                ids.append(t); att.append(1); pidx.append(p if use_p else -1); p += 1
            if i in mask_cols:
                ids.append(tok.mask_token_id); att.append(0); pidx.append(-1)
            else:
                for t in self._value_ids(row_txt[i]):
                    ids.append(t); att.append(1); pidx.append(-1)
        if cand:
            # update_input: para cada atributo mascarado (ordem das colunas),
            # " candidate <valor do vizinho j>" para j = 1..k, depois [SEP].
            base = p
            for m in sorted(cand):
                for j, s in enumerate(cand[m]):
                    for q, t in enumerate(self._cand_ids):
                        # [ALTERAÇÃO 11] o j-ésimo candidato usa o prompt base + j
                        ids.append(t); att.append(1)
                        pidx.append(base + j * len(self._cand_ids) + q if use_p else -1)
                    for t in self._value_ids(s):
                        ids.append(t); att.append(1); pidx.append(-1)
        return ids, att, pidx

    def _pad_batch(self, seqs):
        """[ALTERAÇÃO 10] truncamento seguro (o original quebrava com padding negativo)."""
        L = self.max_len_
        tok = self.tokenizer_
        n = len(seqs)
        ids = np.full((n, L), tok.pad_token_id, dtype=np.int64)
        att = np.zeros((n, L), dtype=np.int64)
        pid = np.full((n, L), -1, dtype=np.int64)
        for r, (a, b, c) in enumerate(seqs):
            if len(a) > L - 1:
                self._n_truncated += 1
                a, b, c = a[:L - 1], b[:L - 1], c[:L - 1]
            a = a + [tok.sep_token_id]; b = b + [1]; c = c + [-1]
            ids[r, :len(a)] = a; att[r, :len(b)] = b; pid[r, :len(c)] = c
        dev = self.device
        return (torch.from_numpy(ids).to(dev), torch.from_numpy(att).to(dev),
                torch.zeros((n, L), dtype=torch.long, device=dev), torch.from_numpy(pid).to(dev))

    # ------------------------------------------------------- recuperação (Annoy)
    def _row_text(self, row_txt, hide=()):
        """uti/util.py::data_to_text."""
        return "".join(" attribute " + self.text_names_[i] + " value " + ("" if i in hide else row_txt[i])
                       for i in range(self.n_cols_))

    def _embed_texts(self, texts):
        embs = []
        bs = max(self.batch_size, 32)
        for s in range(0, len(texts), bs):
            enc = self.tokenizer_(texts[s:s + bs], max_length=self.max_len_, padding=True,
                                  truncation=True, return_tensors="pt").to(self.device)
            embs.append(self.model_.cls_embedding(enc["input_ids"], enc["attention_mask"]).float().cpu())
        return torch.cat(embs, 0).numpy()

    def _build_index(self, txt, observed):
        from annoy import AnnoyIndex
        complete = np.where(observed.all(axis=1))[0]
        need = self.annoy_k + 1
        if len(complete) < need:
            self._log(f"apenas {len(complete)} linhas completas no treino (< k+1={need}); "
                      "recuperação desativada.")
            self.use_retrieval_ = False
            return
        emb = self._embed_texts([self._row_text(txt[i]) for i in complete])
        index = AnnoyIndex(emb.shape[1], self.annoy_metric)
        for j, v in enumerate(emb):
            index.add_item(j, v)
        index.build(self.annoy_trees)
        self.annoy_ = index
        self.index_rows_ = complete                       # índice Annoy -> linha do treino
        self.index_txt_ = [txt[i] for i in complete]      # valores formatados dos vizinhos
        self._log(f"índice Annoy com {len(complete)} linhas completas.")

    def _candidates(self, rows_txt, masks, self_rows=None):
        """[ALTERAÇÃO 15] consulta feita com o texto observado (sem os valores
        mascarados/ausentes). [ALTERAÇÃO 16] no treino a própria linha é excluída."""
        texts = [self._row_text(t, hide=m) for t, m in zip(rows_txt, masks)]
        q = self._embed_texts(texts)
        out = []
        for r, (vec, m) in enumerate(zip(q, masks)):
            if not m:
                out.append(None); continue
            nn_idx = self.annoy_.get_nns_by_vector(vec, self.annoy_k + 1)
            if self_rows is not None:
                nn_idx = [j for j in nn_idx if self.index_rows_[j] != self_rows[r]]
            nn_idx = nn_idx[:self.annoy_k]
            out.append({c: [self.index_txt_[j][c] for j in nn_idx] for c in sorted(m)})
        return out

    # --------------------------------------------------------------- perda
    def _res_loss(self, out, true, mask_list):
        """models/loss_function.py::get_res_loss."""
        all_loss = 0
        cur = 0
        for f_i, field in enumerate(self.fields_):
            col = self.fields_dict_[f_i]
            dim = field.dim()
            rows = torch.nonzero(mask_list[:, col] == 1, as_tuple=True)[0]
            if len(rows) > 0:
                if field.data_type == "Categorical Data":
                    targets = torch.argmax(true[rows, cur:cur + dim], dim=1)
                    loss = nn.functional.cross_entropy(out[rows, cur:cur + dim], targets) + 0.1
                else:
                    loss = nn.functional.mse_loss(out[rows, cur:cur + 1], true[rows, cur:cur + 1])
                all_loss = all_loss + loss
            cur += dim
        return all_loss

    def _sample_mask(self, observed_row, rng):
        """TrainDataSet: escolhe de 1 a todas as células observadas das colunas a imputar."""
        cand = [i for i in self.impute_idx_ if observed_row[i]]
        if not cand:
            return set()
        k = rng.randint(1, len(cand))
        return set(rng.sample(cand, k))

    def _run_batch(self, rows, masks, txt, retrieval_self=False):
        cands = None
        if self.use_retrieval_:
            cands = self._candidates([txt[r] for r in rows], masks,
                                     self_rows=rows if retrieval_self else None)
        seqs = [self._build_sequence(txt[r], masks[b], cands[b] if cands else None)
                for b, r in enumerate(rows)]
        ids, att, tt, pid = self._pad_batch(seqs)
        return self.model_(ids, att, tt, pid)

    # ---------------------------------------------------------------- fit
    def fit(self, X, y=None):
        from transformers import BertConfig, BertModel, BertTokenizer

        seed_everything(self.seed)
        df = self._to_frame(X)
        self.columns_ = [str(c) for c in df.columns]
        df.columns = self.columns_
        self.n_cols_ = df.shape[1]
        self.text_names_ = [str(c) for c in (self.feature_names or self.columns_)]
        if len(self.text_names_) != self.n_cols_:
            raise ValueError("feature_names deve ter o mesmo número de colunas de X")

        cat_idx = self._resolve_cols(self.categorical_columns, self.columns_) or []
        imp_idx = self._resolve_cols(self.impute_columns, self.columns_)
        self.impute_idx_ = imp_idx if imp_idx is not None else list(range(self.n_cols_))
        self.cat_idx_ = [i for i in cat_idx]
        observed = df.notna().values

        # fields (Data_convert): um por coluna a imputar, na ordem das colunas
        self.fields_, self.fields_dict_ = [], {}
        for c in self.impute_idx_:
            if c in self.cat_idx_:
                f = CategoricalField().learn(df.iloc[:, c].values)
            else:
                f = NumericalField(self.numeric_encoding).learn(df.iloc[:, c].astype(float).values)
            self.fields_dict_[len(self.fields_)] = c
            self.fields_.append(f)
        out_dim = sum(f.dim() for f in self.fields_)

        # nan_feed_data: alvo codificado (zero onde falta)
        blocks = []
        for f_i, f in enumerate(self.fields_):
            c = self.fields_dict_[f_i]
            if f.data_type == "Categorical Data":
                blocks.append(f.convert(df.iloc[:, c].values))
            else:
                v = df.iloc[:, c].astype(float).values
                b = f.convert(np.nan_to_num(v, nan=0.0)).astype(np.float32)
                b[~observed[:, c]] = 0.0
                blocks.append(b)
        true_all = torch.tensor(np.concatenate(blocks, axis=1), dtype=torch.float32, device=self.device)

        # tokenizer + modelos (models/model_util.py::get_model)
        self._log(f"carregando {self.model_name_or_path} em {self.device}")
        self.tokenizer_ = BertTokenizer.from_pretrained(self.model_name_or_path)
        config = BertConfig.from_pretrained(self.model_name_or_path)
        bert_model = BertModel.from_pretrained(self.model_name_or_path)
        frozen_bert = BertModel.from_pretrained(self.model_name_or_path)
        tok = self.tokenizer_
        self._tok_cache = {}
        self._begin_ids = tok.encode(" attribute ", add_special_tokens=False)
        self._end_ids = tok.encode(" value ", add_special_tokens=False)
        self._cand_ids = tok.encode(" candidate ", add_special_tokens=False)
        self._attr_ids = [tok.encode(n, add_special_tokens=False) for n in self.text_names_]
        n_prompt = self.n_cols_ * (len(self._begin_ids) + len(self._end_ids))
        if self.use_retrieval:
            n_prompt += self.annoy_k * len(self._cand_ids)
        self.model_ = BertFillModel(bert_model, frozen_bert, config.hidden_size, self.hidden_dim,
                                    out_dim, self.fields_, n_prompt, self.prompt_tuning).to(self.device)

        # textos formatados de cada célula
        txt = [[self._fmt(v) for v in row] for row in df.itertuples(index=False, name=None)]

        # tamanho máximo de sequência
        need = max(len(self._build_sequence(t, set())[0]) for t in txt) + 1
        if self.use_retrieval:
            longest_val = max((len(self._value_ids(s)) for t in txt for s in t), default=1)
            need += self.annoy_k * (len(self._cand_ids) + longest_val)
        hard_max = getattr(config, "max_position_embeddings", 512)
        self.max_len_ = int(min(max(self.max_input_len, need), hard_max))
        if self.max_len_ != self.max_input_len:
            self._log(f"max_input_len ajustado de {self.max_input_len} para {self.max_len_} "
                      f"(sequência mais longa: {need} tokens)")
        self._n_truncated = 0

        self.use_retrieval_ = bool(self.use_retrieval)
        if self.use_retrieval_:
            self._build_index(txt, observed)

        # otimizadores (models/model_train.py::train_impute_model)
        m = self.model_
        no_decay = ["bias", "LayerNorm.weight"]
        groups = [
            {"params": [p for n, p in m.encoder.named_parameters() if not any(nd in n for nd in no_decay)],
             "weight_decay": 0.01},
            {"params": [p for n, p in m.encoder.named_parameters() if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
            {"params": m.decoder.parameters()},
        ]
        optimizer = torch.optim.AdamW(groups, lr=self.learning_rate, eps=self.adam_epsilon)
        emb_opt = None
        if self.prompt_tuning:
            emb_opt = torch.optim.AdamW(m.prompt_embeddings.parameters(), lr=self.learning_rate * 10,
                                        eps=self.adam_epsilon)

        # [ALTERAÇÃO 3] máscaras fixas para seleção de modelo (sem verdade de campo)
        rng = random.Random(self.seed)
        n = len(df)
        val_masks = [self._sample_mask(observed[r], rng) for r in range(n)]
        mask_rng = random.Random(self.seed + 1)

        def mask_tensor(rows, masks):
            ml = np.zeros((len(rows), self.n_cols_), dtype=np.int64)
            for b, mk in enumerate(masks):
                for c in mk:
                    ml[b, c] = 1
            return torch.from_numpy(ml).to(self.device)

        best_loss, best_epoch, best_state = math.inf, 0, None
        order = list(range(n))
        for epoch in range(1, self.epochs + 1):
            m.train()
            rng.shuffle(order)  # DataLoader(shuffle=True)
            tot, nb = 0.0, 0
            for s in range(0, n, self.batch_size):
                rows = order[s:s + self.batch_size]
                masks = [self._sample_mask(observed[r], mask_rng) for r in rows]
                optimizer.zero_grad()
                if emb_opt is not None:
                    emb_opt.zero_grad()
                out = self._run_batch(rows, masks, txt, retrieval_self=True)
                loss = self._res_loss(out, true_all[rows], mask_tensor(rows, masks))
                if torch.is_tensor(loss):
                    loss.backward()
                    optimizer.step()
                    if emb_opt is not None:
                        emb_opt.step()
                    tot += loss.item(); nb += 1
            msg = f"época {epoch}/{self.epochs} - loss treino {tot / max(nb, 1):.4f}"

            if epoch % self.eval_every == 0 or epoch == self.epochs:
                vl = self._eval_loss(range(n), val_masks, txt, true_all, mask_tensor)
                msg += f" | loss validação (máscara fixa) {vl:.4f}"
                # [ALTERAÇÃO 4] cópia real do melhor estado
                if vl <= best_loss:
                    best_loss, best_epoch = vl, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()
                                  if not k.startswith("frozen.")}
            self._log(msg)

        if best_state is not None:
            m.load_state_dict(best_state, strict=False)
        self.best_epoch_, self.best_val_loss_ = best_epoch, best_loss
        if self._n_truncated:
            self._log(f"aviso: {self._n_truncated} sequências truncadas em {self.max_len_} tokens")
        self._log(f"melhor época: {best_epoch} (loss validação {best_loss:.4f})")
        m.eval()
        return self

    @torch.no_grad()
    def _eval_loss(self, rows, masks, txt, true_all, mask_tensor):
        self.model_.eval()
        rows = list(rows)
        tot, nb = 0.0, 0
        for s in range(0, len(rows), self.batch_size):
            r = rows[s:s + self.batch_size]
            mk = [masks[i] for i in r]
            out = self._run_batch(r, mk, txt, retrieval_self=True)
            loss = self._res_loss(out, true_all[r], mask_tensor(r, mk))
            if torch.is_tensor(loss):
                tot += loss.item(); nb += 1
        self.model_.train()
        return tot / max(nb, 1)

    # ----------------------------------------------------------- transform
    @torch.no_grad()
    def transform(self, X, return_dataframe: bool = False):
        """Preenche as células ausentes das colunas a imputar.

        Valores observados são devolvidos sem alteração. Retorna np.ndarray
        (como os imputadores do sklearn) ou DataFrame se return_dataframe=True.
        """
        if not hasattr(self, "model_"):
            raise RuntimeError("chame fit antes de transform")
        df = self._to_frame(X)
        missing = df.isna().values
        txt = [[self._fmt(v) for v in row] for row in df.itertuples(index=False, name=None)]
        self.model_.eval()
        self._n_truncated = 0

        rows_all = [r for r in range(len(df)) if missing[r, self.impute_idx_].any()]
        result = df.copy().astype(object)
        for s in range(0, len(rows_all), self.batch_size):
            rows = rows_all[s:s + self.batch_size]
            # TestDataSet: toda célula ausente vira [MASK]
            masks = [set(np.where(missing[r])[0].tolist()) for r in rows]
            out = self._run_batch(rows, masks, txt, retrieval_self=False).float().cpu().numpy()
            cur = 0
            for f_i, f in enumerate(self.fields_):
                c = self.fields_dict_[f_i]
                vals = f.reverse(out[:, cur:cur + f.dim()])
                for b, r in enumerate(rows):
                    if missing[r, c]:
                        result.iat[r, c] = vals[b]
                cur += f.dim()
        if self._n_truncated:
            self._log(f"aviso: {self._n_truncated} sequências truncadas em {self.max_len_} tokens")

        try:
            result = result.astype(float)
        except (TypeError, ValueError):
            pass
        if return_dataframe:
            if isinstance(X, pd.DataFrame):
                result.index = X.index
                result.columns = X.columns
            return result
        return result.values

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X).transform(X, **kw)