from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")

BASE_DIR = Path(__file__).resolve().parent
CAMINHO_DADOS = BASE_DIR / "dados_climatizacao_simulados.csv"
PASTA_RESULTADOS = BASE_DIR / "resultados"

VARIAVEIS_NUMERICAS = ["temperatura", "umidade", "quantidade_pessoas", "horario"]


def salvar_figura(nome_arquivo):
    #Salva a figura atual na pasta de resultados.
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    caminho = PASTA_RESULTADOS / nome_arquivo
    plt.tight_layout()
    plt.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close()
    return caminho


def gerar_base_simulada(n_registros=180, random_state=42):
    #Gera uma base simulada caso o CSV nao exista.
    rng = np.random.default_rng(random_state)

    registros = pd.DataFrame(
        {
            "temperatura": rng.uniform(18, 35, n_registros).round(1),
            "umidade": rng.uniform(40, 90, n_registros).round(0).astype(int),
            "quantidade_pessoas": rng.integers(1, 11, n_registros),
            "horario": rng.integers(0, 24, n_registros),
        }
    )

    periodo_quente = registros["horario"].between(12, 18).astype(int)
    horario_comercial = registros["horario"].between(8, 20).astype(int)

    indice = (
        0.55 * registros["temperatura"]
        + 0.10 * registros["umidade"]
        + 0.85 * registros["quantidade_pessoas"]
        + 1.40 * periodo_quente
        + 0.70 * horario_comercial
    )

    registros["nivel_climatizacao"] = pd.cut(
        indice,
        bins=[-np.inf, 25.0, 32.5, np.inf],
        labels=["Baixo", "Médio", "Alto"],
    ).astype(str)

    return registros


def carregar_dados():
    # Carrega o CSV principal ou gera uma base simulada automaticamente.
    if CAMINHO_DADOS.exists():
        return pd.read_csv(CAMINHO_DADOS)

    df = gerar_base_simulada()
    df.to_csv(CAMINHO_DADOS, index=False)
    return df


def analisar_dados(df):
    print("\n=== Primeiras linhas ===")
    print(df.head().to_string(index=False))

    print("\n=== Dimensao da base ===")
    print(df.shape)

    print("\n=== Estatisticas descritivas ===")
    print(df.describe().to_string())

    print("\n=== Distribuicao das classes ===")
    print(df["nivel_climatizacao"].value_counts().to_string())

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="nivel_climatizacao", order=["Baixo", "Médio", "Alto"])
    plt.title("Distribuicao das classes de climatizacao")
    plt.xlabel("Nivel de climatizacao")
    plt.ylabel("Quantidade de registros")
    print(f"Grafico salvo: {salvar_figura('01_distribuicao_classes.png')}")

    df[VARIAVEIS_NUMERICAS].hist(figsize=(12, 8), bins=12)
    plt.suptitle("Histogramas das variaveis de entrada", y=1.02)
    print(f"Grafico salvo: {salvar_figura('02_histogramas.png')}")

    plt.figure(figsize=(12, 7))
    for i, coluna in enumerate(VARIAVEIS_NUMERICAS, start=1):
        plt.subplot(2, 2, i)
        sns.boxplot(
            data=df,
            x="nivel_climatizacao",
            y=coluna,
            order=["Baixo", "Médio", "Alto"],
        )
        plt.title(f"Boxplot de {coluna}")
        plt.xlabel("Nivel de climatizacao")
    print(f"Grafico salvo: {salvar_figura('03_boxplots.png')}")

    plt.figure(figsize=(7, 5))
    correlacao = df[VARIAVEIS_NUMERICAS].corr()
    sns.heatmap(correlacao, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Matriz de correlacao")
    print(f"Grafico salvo: {salvar_figura('04_matriz_correlacao.png')}")


def treinar_arvore_decisao(df):
    # Treina e avalia a Arvore de Decisao.
    df_modelo = df.copy()

    print("\n=== Valores ausentes ===")
    print(df_modelo.isnull().sum().to_string())

    label_encoder = LabelEncoder()
    df_modelo["nivel_climatizacao_cod"] = label_encoder.fit_transform(
        df_modelo["nivel_climatizacao"]
    )

    print("\n=== Mapeamento das classes ===")
    for codigo, classe in enumerate(label_encoder.classes_):
        print(f"{codigo}: {classe}")

    X = df_modelo[VARIAVEIS_NUMERICAS]
    y = df_modelo["nivel_climatizacao_cod"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    modelo = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=4,
        random_state=42,
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)

    print("\n=== Avaliacao do modelo ===")
    print(f"Acuracia: {acuracia:.3f}")
    print("\nRelatorio de classificacao:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            digits=3,
        )
    )

    matriz = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matriz,
        annot=True,
        cmap="Blues",
        fmt="d",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
    )
    plt.title("Matriz de confusao")
    plt.xlabel("Classe prevista")
    plt.ylabel("Classe real")
    print(f"Grafico salvo: {salvar_figura('05_matriz_confusao.png')}")

    plt.figure(figsize=(18, 8))
    plot_tree(
        modelo,
        feature_names=VARIAVEIS_NUMERICAS,
        class_names=label_encoder.classes_,
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Arvore de Decisao")
    print(f"Grafico salvo: {salvar_figura('06_arvore_decisao.png')}")

    regras_textuais = export_text(modelo, feature_names=VARIAVEIS_NUMERICAS)
    caminho_regras = PASTA_RESULTADOS / "regras_arvore_decisao.txt"
    caminho_regras.write_text(regras_textuais, encoding="utf-8")
    print(f"Regras da arvore salvas: {caminho_regras}")

    importancias = pd.DataFrame(
        {
            "variavel": VARIAVEIS_NUMERICAS,
            "importancia": modelo.feature_importances_,
        }
    ).sort_values("importancia", ascending=False)

    plt.figure(figsize=(7, 4))
    sns.barplot(data=importancias, x="importancia", y="variavel")
    plt.title("Importancia das variaveis")
    plt.xlabel("Importancia")
    plt.ylabel("Variavel")
    print(f"Grafico salvo: {salvar_figura('07_importancia_variaveis.png')}")

    return modelo, label_encoder


def criar_sistema_fuzzy():
    # Cria o sistema fuzzy com entradas de temperatura e umidade e saída de potencia.
    temperatura = ctrl.Antecedent(np.arange(15, 41, 1), "temperatura")
    umidade = ctrl.Antecedent(np.arange(30, 101, 1), "umidade")
    potencia = ctrl.Consequent(np.arange(0, 101, 1), "potencia")

    temperatura["baixa"] = fuzz.trimf(temperatura.universe, [15, 18, 24])
    temperatura["media"] = fuzz.trimf(temperatura.universe, [22, 26, 30])
    temperatura["alta"] = fuzz.trimf(temperatura.universe, [28, 35, 40])

    umidade["baixa"] = fuzz.trimf(umidade.universe, [30, 40, 55])
    umidade["media"] = fuzz.trimf(umidade.universe, [50, 65, 80])
    umidade["alta"] = fuzz.trimf(umidade.universe, [75, 90, 100])

    potencia["baixa"] = fuzz.trimf(potencia.universe, [0, 20, 45])
    potencia["media"] = fuzz.trimf(potencia.universe, [35, 55, 75])
    potencia["alta"] = fuzz.trimf(potencia.universe, [65, 85, 100])

    regras = [
        ctrl.Rule(temperatura["alta"] & umidade["alta"], potencia["alta"]),
        ctrl.Rule(temperatura["alta"] & umidade["media"], potencia["alta"]),
        ctrl.Rule(temperatura["media"] & umidade["alta"], potencia["media"]),
        ctrl.Rule(temperatura["media"] & umidade["media"], potencia["media"]),
        ctrl.Rule(temperatura["baixa"] & umidade["baixa"], potencia["baixa"]),
        ctrl.Rule(temperatura["baixa"] & umidade["media"], potencia["baixa"]),
        ctrl.Rule(temperatura["alta"] & umidade["baixa"], potencia["media"]),
        ctrl.Rule(temperatura["media"] & umidade["baixa"], potencia["baixa"]),
        ctrl.Rule(temperatura["baixa"] & umidade["alta"], potencia["media"]),
    ]

    return ctrl.ControlSystem(regras), potencia


def inferir_potencia_fuzzy(sistema_controle, temp, umi):
    # Executa inferencia fuzzy e retorna o valor percentual e a classe textual.
    simulacao = ctrl.ControlSystemSimulation(sistema_controle)
    simulacao.input["temperatura"] = temp
    simulacao.input["umidade"] = umi
    simulacao.compute()

    valor = simulacao.output["potencia"]

    if valor < 40:
        classe = "Baixo"
    elif valor < 70:
        classe = "Médio"
    else:
        classe = "Alto"

    return valor, classe


def executar_fuzzy(sistema_controle):
    # Mostra exemplos da inferencia fuzzy.
    exemplos = [
        {"temperatura": 21, "umidade": 45},
        {"temperatura": 26, "umidade": 70},
        {"temperatura": 31, "umidade": 80},
        {"temperatura": 34, "umidade": 55},
    ]

    resultados = []
    for exemplo in exemplos:
        valor, classe = inferir_potencia_fuzzy(
            sistema_controle,
            exemplo["temperatura"],
            exemplo["umidade"],
        )
        resultados.append(
            {
                **exemplo,
                "potencia_fuzzy_percentual": round(valor, 2),
                "classe_fuzzy": classe,
            }
        )

    resultado_df = pd.DataFrame(resultados)
    caminho = PASTA_RESULTADOS / "exemplos_inferencia_fuzzy.csv"
    resultado_df.to_csv(caminho, index=False)

    print("\n=== Exemplos de inferencia fuzzy ===")
    print(resultado_df.to_string(index=False))
    print(f"Exemplos fuzzy salvos: {caminho}")


def integrar_ml_fuzzy(modelo, label_encoder, sistema_controle):
    # Compara previsões da Árvore de Decisao com as recomendacões fuzzy.
    amostras = [
        {"temperatura": 22, "umidade": 48, "quantidade_pessoas": 2, "horario": 9},
        {"temperatura": 27, "umidade": 68, "quantidade_pessoas": 5, "horario": 15},
        {"temperatura": 32, "umidade": 82, "quantidade_pessoas": 8, "horario": 16},
        {"temperatura": 30, "umidade": 52, "quantidade_pessoas": 10, "horario": 14},
    ]

    resultados = []
    for amostra in amostras:
        entrada_ml = pd.DataFrame([amostra], columns=VARIAVEIS_NUMERICAS)
        pred_cod = modelo.predict(entrada_ml)[0]
        pred_ml = label_encoder.inverse_transform([pred_cod])[0]

        potencia_valor, classe_fuzzy = inferir_potencia_fuzzy(
            sistema_controle,
            amostra["temperatura"],
            amostra["umidade"],
        )

        resultados.append(
            {
                **amostra,
                "previsao_ml": pred_ml,
                "potencia_fuzzy_percentual": round(potencia_valor, 2),
                "classe_fuzzy": classe_fuzzy,
                "comparacao": "Convergente" if pred_ml == classe_fuzzy else "Divergente",
            }
        )

    resultado_df = pd.DataFrame(resultados)
    caminho = PASTA_RESULTADOS / "comparacao_ml_fuzzy.csv"
    resultado_df.to_csv(caminho, index=False)

    print("\n=== Comparacao entre ML e Fuzzy ===")
    print(resultado_df.to_string(index=False))
    print(f"Comparacao salva: {caminho}")


def main():
    PASTA_RESULTADOS.mkdir(exist_ok=True)

    print("Iniciando experimento de climatizacao inteligente...")
    df = carregar_dados()

    analisar_dados(df)
    modelo, label_encoder = treinar_arvore_decisao(df)

    sistema_controle, _ = criar_sistema_fuzzy()
    executar_fuzzy(sistema_controle)
    integrar_ml_fuzzy(modelo, label_encoder, sistema_controle)

    print("\nExecucao concluida.")
    print(f"Arquivos de saida em: {PASTA_RESULTADOS}")


if __name__ == "__main__":
    main()
