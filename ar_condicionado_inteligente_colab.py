"""
Trabalho acadêmico: Ar-condicionado inteligente com Machine Learning e Lógica Fuzzy.

Arquivo preparado para execução no Google Colab.
Dependências principais:
    pandas, numpy, matplotlib, seaborn, scikit-learn e scikit-fuzzy.

No Colab, execute primeiro:
    !pip install scikit-fuzzy
"""

# ============================================================
# 1. INSTALAÇÃO E IMPORTAÇÃO DAS BIBLIOTECAS
# ============================================================

# No Google Colab, descomente a linha abaixo caso o pacote ainda não esteja instalado.
# !pip install scikit-fuzzy

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import skfuzzy as fuzz
from IPython.display import display
from skfuzzy import control as ctrl
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")


# ============================================================
# 2. CRIAÇÃO OU CARREGAMENTO DA BASE DE DADOS
# ============================================================

CAMINHO_DADOS = "dados_climatizacao_simulados.csv"


def gerar_base_simulada(n_registros=180, random_state=42):
    """
    Gera uma base simulada realista para o problema de climatização.

    As regras de geração aproximam uma situação prática:
    - Temperaturas mais altas aumentam a necessidade de climatização.
    - Umidade elevada piora a sensação térmica.
    - Mais pessoas no ambiente elevam a carga térmica.
    - Horários comerciais e de tarde tendem a aumentar o uso do ambiente.
    """
    rng = np.random.default_rng(random_state)

    temperatura = rng.uniform(18, 35, n_registros).round(1)
    umidade = rng.uniform(40, 90, n_registros).round(0).astype(int)
    quantidade_pessoas = rng.integers(1, 11, n_registros)
    horario = rng.integers(0, 24, n_registros)

    registros = pd.DataFrame(
        {
            "temperatura": temperatura,
            "umidade": umidade,
            "quantidade_pessoas": quantidade_pessoas,
            "horario": horario,
        }
    )

    # Pontuação sintética para representar a necessidade de climatização.
    # Ela combina variáveis físicas e contexto de ocupação.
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


if os.path.exists(CAMINHO_DADOS):
    df = pd.read_csv(CAMINHO_DADOS)
else:
    df = gerar_base_simulada()
    df.to_csv(CAMINHO_DADOS, index=False)

print("Primeiras linhas da base:")
display(df.head())

print("\nDimensão da base:", df.shape)
print("\nTipos de dados:")
display(df.dtypes)


# ============================================================
# 3. ANÁLISE EXPLORATÓRIA DOS DADOS
# ============================================================

print("\nEstatísticas descritivas:")
display(df.describe())

print("\nDistribuição das classes:")
display(df["nivel_climatizacao"].value_counts())

plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="nivel_climatizacao", order=["Baixo", "Médio", "Alto"])
plt.title("Distribuição das classes de climatização")
plt.xlabel("Nível de climatização")
plt.ylabel("Quantidade de registros")
plt.show()

variaveis_numericas = ["temperatura", "umidade", "quantidade_pessoas", "horario"]

df[variaveis_numericas].hist(figsize=(12, 8), bins=12)
plt.suptitle("Histogramas das variáveis de entrada", y=1.02)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 7))
for i, coluna in enumerate(variaveis_numericas, start=1):
    plt.subplot(2, 2, i)
    sns.boxplot(data=df, x="nivel_climatizacao", y=coluna, order=["Baixo", "Médio", "Alto"])
    plt.title(f"Boxplot de {coluna}")
    plt.xlabel("Nível de climatização")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
correlacao = df[variaveis_numericas].corr()
sns.heatmap(correlacao, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matriz de correlação entre variáveis numéricas")
plt.show()

print(
    "\nInsights esperados: temperaturas e umidades maiores aparecem com maior "
    "frequência nas classes Médio e Alto. A quantidade de pessoas também "
    "contribui para elevar a carga térmica do ambiente."
)


# ============================================================
# 4. PRÉ-PROCESSAMENTO
# ============================================================

print("\nValores ausentes por coluna:")
display(df.isnull().sum())

# A base simulada não possui valores ausentes. Ainda assim, a checagem é mantida
# para demonstrar uma etapa essencial de pré-processamento.
df_modelo = df.copy()

label_encoder = LabelEncoder()
df_modelo["nivel_climatizacao_cod"] = label_encoder.fit_transform(
    df_modelo["nivel_climatizacao"]
)

print("\nMapeamento das classes:")
for codigo, classe in enumerate(label_encoder.classes_):
    print(f"{codigo}: {classe}")

X = df_modelo[variaveis_numericas]
y = df_modelo["nivel_climatizacao_cod"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

print("\nTamanho do conjunto de treino:", X_train.shape)
print("Tamanho do conjunto de teste:", X_test.shape)


# ============================================================
# 5. MODELO DE MACHINE LEARNING: ÁRVORE DE DECISÃO
# ============================================================

modelo_arvore = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    min_samples_leaf=4,
    random_state=42,
)

modelo_arvore.fit(X_train, y_train)
y_pred = modelo_arvore.predict(X_test)

acuracia = accuracy_score(y_test, y_pred)
print(f"\nAcurácia do modelo: {acuracia:.3f}")

print("\nRelatório de classificação:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        digits=3,
    )
)

matriz_confusao = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    matriz_confusao,
    annot=True,
    cmap="Blues",
    fmt="d",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
)
plt.title("Matriz de confusão")
plt.xlabel("Classe prevista")
plt.ylabel("Classe real")
plt.show()

plt.figure(figsize=(18, 8))
plot_tree(
    modelo_arvore,
    feature_names=variaveis_numericas,
    class_names=label_encoder.classes_,
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Visualização da Árvore de Decisão")
plt.show()

print("\nRegras textuais aprendidas pela árvore:")
print(
    export_text(
        modelo_arvore,
        feature_names=variaveis_numericas,
    )
)

importancias = pd.DataFrame(
    {
        "variavel": variaveis_numericas,
        "importancia": modelo_arvore.feature_importances_,
    }
).sort_values("importancia", ascending=False)

plt.figure(figsize=(7, 4))
sns.barplot(data=importancias, x="importancia", y="variavel")
plt.title("Importância das variáveis na Árvore de Decisão")
plt.xlabel("Importância")
plt.ylabel("Variável")
plt.show()


# ============================================================
# 6. SISTEMA FUZZY COM SCIKIT-FUZZY
# ============================================================

# Universos de discurso das variáveis.
temperatura = ctrl.Antecedent(np.arange(15, 41, 1), "temperatura")
umidade = ctrl.Antecedent(np.arange(30, 101, 1), "umidade")
potencia = ctrl.Consequent(np.arange(0, 101, 1), "potencia")

# Funções de pertinência triangulares para temperatura.
temperatura["baixa"] = fuzz.trimf(temperatura.universe, [15, 18, 24])
temperatura["media"] = fuzz.trimf(temperatura.universe, [22, 26, 30])
temperatura["alta"] = fuzz.trimf(temperatura.universe, [28, 35, 40])

# Funções de pertinência triangulares para umidade.
umidade["baixa"] = fuzz.trimf(umidade.universe, [30, 40, 55])
umidade["media"] = fuzz.trimf(umidade.universe, [50, 65, 80])
umidade["alta"] = fuzz.trimf(umidade.universe, [75, 90, 100])

# Funções de pertinência triangulares para potência.
potencia["baixa"] = fuzz.trimf(potencia.universe, [0, 20, 45])
potencia["media"] = fuzz.trimf(potencia.universe, [35, 55, 75])
potencia["alta"] = fuzz.trimf(potencia.universe, [65, 85, 100])

temperatura.view()
plt.title("Funções de pertinência da temperatura")
plt.show()

umidade.view()
plt.title("Funções de pertinência da umidade")
plt.show()

potencia.view()
plt.title("Funções de pertinência da potência")
plt.show()

# Regras fuzzy. As seis primeiras correspondem ao mínimo solicitado.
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

sistema_controle = ctrl.ControlSystem(regras)
sistema_fuzzy = ctrl.ControlSystemSimulation(sistema_controle)


def inferir_potencia_fuzzy(temp, umi):
    """
    Executa fuzzificação, inferência e defuzzificação para uma condição ambiental.

    Retorna a potência crisp em porcentagem e uma classe textual interpretável.
    """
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


exemplos_fuzzy = pd.DataFrame(
    [
        {"temperatura": 21, "umidade": 45},
        {"temperatura": 26, "umidade": 70},
        {"temperatura": 31, "umidade": 80},
        {"temperatura": 34, "umidade": 55},
    ]
)

resultados_fuzzy = []
for _, linha in exemplos_fuzzy.iterrows():
    valor, classe = inferir_potencia_fuzzy(linha["temperatura"], linha["umidade"])
    resultados_fuzzy.append(
        {
            "temperatura": linha["temperatura"],
            "umidade": linha["umidade"],
            "potencia_fuzzy_percentual": round(valor, 2),
            "classe_fuzzy": classe,
        }
    )

print("\nExemplos de inferência fuzzy:")
display(pd.DataFrame(resultados_fuzzy))

sistema_fuzzy.input["temperatura"] = 31
sistema_fuzzy.input["umidade"] = 80
sistema_fuzzy.compute()
potencia.view(sim=sistema_fuzzy)
plt.title("Exemplo de defuzzificação para 31°C e 80% de umidade")
plt.show()


# ============================================================
# 7. INTEGRAÇÃO ENTRE MACHINE LEARNING E FUZZY
# ============================================================

def integrar_ml_fuzzy(amostra):
    """
    Compara a previsão da Árvore de Decisão com a recomendação do sistema fuzzy.

    A árvore usa quatro variáveis: temperatura, umidade, quantidade de pessoas e horário.
    O fuzzy usa temperatura e umidade para produzir uma potência interpretável.
    """
    entrada_ml = pd.DataFrame([amostra], columns=variaveis_numericas)
    pred_cod = modelo_arvore.predict(entrada_ml)[0]
    pred_ml = label_encoder.inverse_transform([pred_cod])[0]

    potencia_valor, classe_fuzzy = inferir_potencia_fuzzy(
        amostra["temperatura"],
        amostra["umidade"],
    )

    convergencia = "Convergente" if pred_ml == classe_fuzzy else "Divergente"

    return {
        "temperatura": amostra["temperatura"],
        "umidade": amostra["umidade"],
        "quantidade_pessoas": amostra["quantidade_pessoas"],
        "horario": amostra["horario"],
        "previsao_ml": pred_ml,
        "potencia_fuzzy_percentual": round(potencia_valor, 2),
        "classe_fuzzy": classe_fuzzy,
        "comparacao": convergencia,
    }


amostras_integracao = [
    {"temperatura": 22, "umidade": 48, "quantidade_pessoas": 2, "horario": 9},
    {"temperatura": 27, "umidade": 68, "quantidade_pessoas": 5, "horario": 15},
    {"temperatura": 32, "umidade": 82, "quantidade_pessoas": 8, "horario": 16},
    {"temperatura": 30, "umidade": 52, "quantidade_pessoas": 10, "horario": 14},
]

resultado_integrado = pd.DataFrame(
    [integrar_ml_fuzzy(amostra) for amostra in amostras_integracao]
)

print("\nComparação entre ML e Fuzzy:")
display(resultado_integrado)

print(
    "\nInterpretação da integração: quando ML e Fuzzy convergem, há maior "
    "confiança na recomendação. Quando divergem, normalmente o ML pode estar "
    "capturando fatores contextuais, como ocupação e horário, enquanto o fuzzy "
    "mantém uma regra interpretável baseada em temperatura e umidade."
)


# ============================================================
# 8. CONCLUSÃO DO EXPERIMENTO COMPUTACIONAL
# ============================================================

print(
    "\nConclusão: a Árvore de Decisão permite prever o nível de climatização "
    "com regras interpretáveis, enquanto o sistema fuzzy transforma variáveis "
    "ambientais em uma recomendação gradual de potência. A combinação dos dois "
    "métodos oferece uma solução explicável e adequada para controle inteligente "
    "de ar-condicionado."
)
