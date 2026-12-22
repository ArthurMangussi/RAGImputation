# -*- coding: utf-8 -*

#  =============================================================================
# Aeronautics Institute of Technologies (ITA) - Brazil
# University of Coimbra (UC) - Portugal
# Arthur Dantas Mangussi - mangussiarthur@gmail.com
# =============================================================================

__author__ = "Arthur Dantas Mangussi"


# KNN, Dumb
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.compose import ColumnTransformer

# MICE, GAIN, missForest (HyperImpute)
import numpy as np
import torch
from hyperimpute.plugins.imputers import Imputers
from hyperimpute.plugins.imputers.plugin_gain import GainImputation
from hyperimpute.utils.distributions import enable_reproducible_results
from hyperimpute.plugins.imputers._hyperimpute_internals import IterativeErrorCorrection


def _impute_single_column_loc(self, X, col, train):
    """Mesma lógica de IterativeErrorCorrection._impute_single_column (HyperImpute 0.1.17),
    trocando a atribuição encadeada X[col][mask] = ... por X.loc[mask, col] = ....
    No pandas >= 3 (copy-on-write) a versão original não grava nada, e o missForest
    devolve a imputação inicial (média) sem avisar."""
    mask = self.mask[col]
    if mask.sum() == 0:
        return X
    covs = X[self._get_neighbors_for_col(col)]
    X_train, y_train = covs[~mask], X[col][~mask]
    if col in self.categorical_cols:
        y_train = y_train.astype(int)
    if len(np.unique(y_train)) == 1:
        X.loc[mask, col] = np.asarray(y_train)[0]
        return X
    est = self.column_to_model[col]
    if train:
        est.fit(X_train, y_train)
    X.loc[mask, col] = est.predict(covs[mask]).values.squeeze()
    col_min, col_max = self.limits[col]
    X.loc[mask, col] = np.clip(X.loc[mask, col], col_min, col_max)
    return X


IterativeErrorCorrection._impute_single_column = _impute_single_column_loc


# RAG Imputer
from algorithms.rag_imputer import RAGImputer

# MIPLM (BERT + prompt treinável + recuperação opcional)
from algorithms.miplm import MIPLMImputer

# LLM
from algorithms.llm import MAPPED_LLMS, LLMWrapper


# from tabpfn_extensions import unsupervised

import pandas as pd
import warnings

from utils.MeLogSingle import MeLogger

# Ignorar todos os avisos
warnings.filterwarnings("ignore")


class HyperImputeAdapter:
    """fit/transform sobre um plugin do HyperImpute, devolvendo np.ndarray.

    Os dados entram como ndarray nos dois passos, para que fit e transform vejam
    as mesmas colunas (0..n-1) mesmo que o treino seja um DataFrame e o teste não.

    GAIN: o GainPlugin do HyperImpute não treina no fit (_fit não faz nada) e treina
    no transform, sobre os dados passados ali, com os valores padrão da
    GainImputation (ignora batch_size/n_epochs do plugin). Aqui a mesma
    GainImputation é treinada no fit (dados de treino) e só aplicada no transform.

    missForest: no HyperImpute ele também só aprende no transform (fit_transform
    sobre os dados passados). Aqui o transform roda sobre [treino; X] e devolve as
    linhas de X, de modo que as florestas aprendem com o treino observado. Os
    valores ausentes de X nunca são vistos.

    MICE: IterativeImputer do sklearn por dentro; já aprende no fit.
    """

    def __init__(self, name: str, random_state: int = 42, **params):
        self.name = name
        self.random_state = random_state
        self.params = params

    @staticmethod
    def _to_array(X):
        return np.asarray(X.values if hasattr(X, "values") else X, dtype=float)

    def fit(self, X, y=None):
        X = self._to_array(X)
        if self.name == "gain":
            enable_reproducible_results(self.random_state)
            self._model = GainImputation(**self.params)
            self._model.fit(torch.tensor(X, dtype=torch.float32))
        elif self.name == "missforest":
            self._X_train = X
        else:
            self._model = Imputers().get(self.name, random_state=self.random_state, **self.params)
            self._model.fit(X)
        return self

    def transform(self, X):
        X = self._to_array(X)
        if self.name == "gain":
            out = self._model.transform(torch.tensor(X, dtype=torch.float32))
            out = out.numpy() if torch.is_tensor(out) else np.asarray(out)
        elif self.name == "missforest":
            model = Imputers().get("missforest", random_state=self.random_state, **self.params)
            both = np.vstack([self._X_train, X])
            out = np.asarray(model.fit_transform(both), dtype=float)[len(self._X_train):]
        else:
            out = np.asarray(self._model.transform(X), dtype=float)
        # mantém os observados exatamente como vieram
        return np.where(np.isnan(X), out, X)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class ModelsImputation:
    def __init__(self):
        self._logger = MeLogger()

    # ------------------------------------------------------------------------
    @staticmethod
    def model_mice(dataset_train: pd.DataFrame, random_state: int = 42):
        imputer = HyperImputeAdapter("mice", random_state=random_state)
        return imputer.fit(dataset_train)

    # ------------------------------------------------------------------------
    @staticmethod
    def model_gain(dataset_train: pd.DataFrame, random_state: int = 42):
        
        imputer = HyperImputeAdapter("gain", random_state=random_state,
                                     batch_size=32)
        return imputer.fit(dataset_train)

    # ------------------------------------------------------------------------
    @staticmethod
    def model_missForest(dataset_train: pd.DataFrame, random_state: int = 42):
        imputer = HyperImputeAdapter("missforest", random_state=random_state)
        return imputer.fit(dataset_train)

    # ------------------------------------------------------------------------
    @staticmethod
    def model_knn(dataset_train: pd.DataFrame):
        imputer = KNNImputer(n_neighbors=5)
        knn = imputer.fit(dataset_train.iloc[:, :].values)

        return knn

    # ------------------------------------------------------------------------
    @staticmethod
    def model_dumb(dataset_train: pd.DataFrame, binary_vals: list[str]):

        numeric_imputer = SimpleImputer(strategy="mean")
        categorical_imputer = SimpleImputer(strategy="most_frequent")

        num_vals = [col for col in dataset_train.columns if col not in binary_vals]
        try:
            copy_binary_vals = binary_vals.copy()
            copy_binary_vals.remove("target")
        except ValueError:
            print(binary_vals)

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_imputer, num_vals),
                ("cat", categorical_imputer, copy_binary_vals),
            ]
        )

        dumb = preprocessor.fit(dataset_train)
        return dumb


    # ------------------------------------------------------------------------
    def choose_model(self, model: str, x_train, **kwargs):
        match model:

            case "mice":
                self._logger.info("[MICE] Training...")
                return ModelsImputation.model_mice(x_train, kwargs.get("random_state", 42))

            case "knn":
                self._logger.info("[KNN] Training...")
                return ModelsImputation.model_knn(x_train)

            case "mean":
                self._logger.info("[MEAN] Training...")
                return ModelsImputation.model_dumb(x_train, kwargs["binary_val"])

            case "gain":
                self._logger.info("[GAIN] Training...")
                return ModelsImputation.model_gain(x_train, kwargs.get("random_state", 42))

            case "missForest":
                self._logger.info("[missForest] Training...")
                return ModelsImputation.model_missForest(x_train, kwargs.get("random_state", 42))

            case "ragGemini":
                self._logger.info("[RAGImputer] Training...")
                imputer = RAGImputer(
                    n_neighbors=kwargs.get("n_neighbors", 3),
                    feature_weighting=kwargs.get("feature_weighting", "correlation"),
                    llm_model_name=kwargs.get("llm_model_name", "gemini-3-flash-preview"),
                    llm_api=kwargs.get("llm_api", "gemini"),
                    dataset_name=kwargs.get("dataset_name", "Unknown Dataset"),
                    llm_batch_size=kwargs.get("llm_batch_size", 1),
                )
                imputer.fit(x_train)
                return imputer

            case "miplm" | "miplmRAG":
                # "miplm"    = configuração padrão do main.py (prompt tuning, sem Annoy)
                # "miplmRAG" = mesma rede + vizinhos recuperados com Annoy (use_annoy)
                self._logger.info(f"[{model}] Training...")
                imputer = MIPLMImputer(
                    model_name_or_path=kwargs.get("miplm_model_path", "bert-base-uncased"),
                    categorical_columns=kwargs.get("binary_val", None),
                    feature_names=kwargs.get("feature_names", None),
                    epochs=kwargs.get("miplm_epochs", 50),
                    batch_size=kwargs.get("miplm_batch_size", 8),
                    use_retrieval=(model == "miplmRAG"),
                    annoy_k=kwargs.get("annoy_k", 5),
                    device=kwargs.get("device", None),
                )
                return imputer.fit(x_train)

            case _ if model in MAPPED_LLMS:
                self._logger.info(f"[{model}] Training (LLMWrapper)...")
                feature_names = kwargs.get("feature_names", None)
                if feature_names is None:
                    # fallback if feature_names not provided, try to extract from x_test
                    x_t = kwargs.get("x_test")
                    if hasattr(x_t, "columns"):
                        feature_names = list(x_t.columns)
                    else:
                        feature_names = [f"x{i}" for i in range(x_train.shape[1])]

                wrapper = LLMWrapper(
                    model_name=model,
                    api=kwargs.get("api", "open_router"),
                    dataset_name=kwargs.get("dataset_name", "Unknown Dataset"),
                    feature_names=feature_names,
                )
                wrapper.fit(x_train)
                return wrapper