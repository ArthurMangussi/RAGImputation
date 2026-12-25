import sys

sys.path.append("./")
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from utils.MyMain import BenchmarkPipeline
from utils.MyUtils import MyPipeline
from utils.MyModels import ModelsImputation
from utils.MyPreprocessing import PreprocessingDatasets
from utils.MeLogSingle import MeLogger
from utils.MyResults import AnalysisResults
from time import sleep
from mdatagen.multivariate.mMNAR import mMNAR
from time import perf_counter
import os

from algorithms.llm import DATASET_NAMES, MAPPED_LLMS

from transformers import logging as transformers_logging
from dotenv import load_dotenv

load_dotenv()

# Isso remove os avisos de carregamento, deixando o console mais limpo
transformers_logging.set_verbosity_error()

# Register RAG in the mapped-LLM table so directory names are consistent
MAPPED_LLMS = {
    **MAPPED_LLMS,
    "ragGPT": "ragGPT",
    "ragGemini": "ragGemini",
    "ragGemma": "ragGemma",
    "knn": "knn",
    "missForest": "missForest",
    "mice": "mice",
    "softImpute": "softImpute",
    "gain": "gain",
}

imputation_time = {}

def pipeline_benchmark_imputation(
    model_impt: str, mecanismo: str, tabela_resultados: dict
):
    "Main pipeline to perform imputation MCAR multivariate mechanism."
    _logger = MeLogger()

    # Cria diretórios para salvar os resultados do experimento
    os.makedirs(
        f"./results/{MAPPED_LLMS[model_impt]}/Tempos/{mecanismo}_Multivariado", exist_ok=True
    )
    os.makedirs(
        f"./results/{MAPPED_LLMS[model_impt]}/Datasets/{mecanismo}_Multivariado", exist_ok=True
    )
    os.makedirs(
        f"./results/{MAPPED_LLMS[model_impt]}/Resultados/{mecanismo}_Multivariado", exist_ok=True
    )

    for md in tabela_resultados["missing_rate"]:
        for dados, nome in zip(
            tabela_resultados["datasets"], tabela_resultados["nome_datasets"]
        ):
            df = dados.copy()
            X = df.drop(columns="target")
            y = df["target"].values
            
            binary_features = MyPipeline.get_binary_features(data=df)
            
            _logger.info(f"Dataset = {nome} com MD = {md} no {model_impt}\n")

            fold = 0
            cv = StratifiedKFold(n_splits=5)
            x_cv = X.values

            
            for train_index, test_index in cv.split(x_cv, y):
                _logger.info(f"Fold = {fold}")
                x_treino, x_teste = x_cv[train_index], x_cv[test_index]
                y_treino, y_teste = y[train_index], y[test_index]

                X_treino = pd.DataFrame(x_treino, columns=X.columns)
                X_teste = pd.DataFrame(x_teste, columns=X.columns)

                # Inicializando o normalizador (scaler)
                scaler = PreprocessingDatasets.inicializa_normalizacao(X_treino)

                # Normalizando os dados
                X_treino_norm = PreprocessingDatasets.normaliza_dados(scaler, X_treino)
                X_teste_norm = PreprocessingDatasets.normaliza_dados(scaler, X_teste)

                # Geração dos missing values em cada conjunto de forma independente
                impt_md_train = mMNAR(
                    X=X_treino_norm,
                    y=y_treino,
                    n_xmiss=X_treino_norm.shape[1],
                    threshold=1,
                )
                X_treino_norm_md = impt_md_train.random(missing_rate=md)
                X_treino_norm_md = X_treino_norm_md.drop(columns="target")

                impt_md_test = mMNAR(
                    X=X_teste_norm,
                    y=y_teste,
                    n_xmiss=X_teste_norm.shape[1],
                    threshold=1,
                )
                X_teste_norm_md = impt_md_test.random(missing_rate=md)
                X_teste_norm_md = X_teste_norm_md.drop(columns="target")

                inicio_imputation = perf_counter()
                attempt = 0
                max_attempts = 3
                while attempt < max_attempts:
                    try:
                        # Inicializando e treinando o modelo
                        model_selected = ModelsImputation()
        
                        model = model_selected.choose_model(
                            model=model_impt,
                            x_train=X_treino_norm_md,
                            x_test=X_teste_norm_md,
                            x_test_complete=X_teste_norm,
                            binary_val=binary_features,
                            x_train_complete=X_treino_norm,
                            input_shape=X_treino_norm.shape[1],
                            n_neighbors = 10,
                            llm_api="gemini",
                            llm_model_name="gemini-3-flash-preview",
                            mode="llm",
                            llm_batch_size=128,
                            dataset_name=DATASET_NAMES.get(nome, nome)
                        )
                        output_md_test_raw = model.transform(
                            X_teste_norm_md.iloc[:, :].values
                        )
                        df_output_md_teste = pd.DataFrame(output_md_test_raw, columns=X.columns)
                        break
                    except Exception as e:
                        attempt += 1
                        if attempt == max_attempts:
                            _logger.info("Max retries reached. Service still unavailable.")
                            raise
                        wait_time = 2 ** attempt
                        print(f"Model overloaded. Retrying in {wait_time}s... (Attempt {attempt}/{max_attempts})")
                        sleep(wait_time)

                fim_imputation = perf_counter()


                imputation_time[f"{model_impt}_mr{md}_fold{fold}_{nome}"] = round(
                    fim_imputation - inicio_imputation, 3
                )

                # Encode das variávies binárias
                output_md_test = MyPipeline.encode_features_categoricas(
                    list_binary_features=binary_features,
                    imputed_dataset=df_output_md_teste,
                )

                # Calculando MAE para a imputação no conjunto de teste
                (
                    mae_teste_mean,
                    mae_teste_std,
                ) = AnalysisResults.gera_resultado_multiva(
                    resposta=output_md_test,
                    dataset_normalizado_md=X_teste_norm_md,
                    dataset_normalizado_original=X_teste_norm,
                )

                tabela_resultados[f"{MAPPED_LLMS[model_impt]}/{nome}/{md}/{fold}/MAE"] = {
                    "teste": round(mae_teste_mean, 3)
                }

                # Dataset imputado
                data_imputed = pd.DataFrame(output_md_test.copy(), columns=X.columns)
                data_imputed["target"] = y_teste
                
                data_imputed.to_csv(
                    f"./results/{MAPPED_LLMS[model_impt]}/Datasets/{mecanismo}_Multivariado/{nome}_{MAPPED_LLMS[model_impt]}_fold{fold}_md{md}.csv",
                    index=False,
                )
                fold += 1

            resultados_final = AnalysisResults.extrai_resultados(tabela_resultados)

            # Resultados da imputação: salvos por dataset para ganhar tempo de processamento
            resultados_mecanismo = (
                AnalysisResults.calcula_metricas_estatisticas_resultados(
                    resultados_final, 1, fold
                )
            )

            resultados_mecanismo.to_csv(
                f"./results/{MAPPED_LLMS[model_impt]}/Resultados/{mecanismo}_Multivariado/{nome}_{MAPPED_LLMS[model_impt]}_{mecanismo}.csv",
            )
            pd.DataFrame({"Tempos": imputation_time}).to_csv(
                f"./results/{MAPPED_LLMS[model_impt]}/Tempos/{mecanismo}_Multivariado/{nome}_{MAPPED_LLMS[model_impt]}_{mecanismo}.csv"
            )

    return _logger.info(f"Imputation_{model_impt}_done!")


if __name__ == "__main__":

    diretorio = os.getenv("PATH_DATASETS")
    datasets = MyPipeline.carrega_datasets(diretorio)

    pipeline = BenchmarkPipeline(datasets)
    tabela_resultados = pipeline.cria_tabela_sintetico()

    mecanismo = "MNAR"
    
    # pipeline_benchmark_imputation("knn", mecanismo, tabela_resultados)
    # pipeline_benchmark_imputation("missForest", mecanismo, tabela_resultados)
    # pipeline_benchmark_imputation("mice", mecanismo, tabela_resultados)
    # pipeline_benchmark_imputation("gain", mecanismo, tabela_resultados)
    pipeline_benchmark_imputation("miplmRAG", mecanismo, tabela_resultados)
    #pipeline_benchmark_imputation("ragGemini", mecanismo, tabela_resultados)
    