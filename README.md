# Controle Inteligente de Climatização

Trabalho acadêmico completo sobre um ar-condicionado inteligente que combina Machine Learning e Lógica Fuzzy.

## Arquivos

- `dados_climatizacao_simulados.csv`: base simulada com 120 registros.
- `ar_condicionado_inteligente_colab.py`: código Python completo para Google Colab.
- `ar_condicionado_inteligente.py`: código Python normal para executar no terminal.
- `relatorio_tecnico.md`: relatório acadêmico com fundamentação, metodologia, resultados esperados e referências.
- `roteiro_slides.md`: estrutura de apresentação em 12 slides.

## Como executar no computador

1. Entre na pasta do projeto:

```bash
cd "C:/climatizacao_inteligente"
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Execute o arquivo Python normal:

```bash
python ar_condicionado_inteligente.py
```

4. Os gráficos, regras da árvore e tabelas de comparação serão salvos automaticamente na pasta `resultados`.

## Como executar no Google Colab

1. Abra o Google Colab.
2. Crie um novo notebook.
3. Faça upload dos arquivos `ar_condicionado_inteligente_colab.py` e `dados_climatizacao_simulados.csv`.
4. Instale a dependência fuzzy:

```python
!pip install scikit-fuzzy
```

5. Copie o conteúdo do arquivo `ar_condicionado_inteligente_colab.py` para células do notebook ou execute o arquivo diretamente.
6. Rode as células em sequência para gerar análise exploratória, métricas, gráficos da árvore, sistema fuzzy e comparação integrada.

## Dependências

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
scikit-fuzzy
```

## Resultado esperado

O código treina uma Árvore de Decisão para classificar o nível de climatização em `Baixo`, `Médio` ou `Alto`. Em seguida, um sistema fuzzy calcula a potência recomendada do ar-condicionado em percentual, usando temperatura e umidade. No final ele compara a previsão do modelo de Machine Learning com a decisão fuzzy.

## Observação acadêmica

A base é simulada, mas foi construída com regras coerentes com situações reais: temperaturas maiores, umidade elevada, maior ocupação e horários de pico tendem a aumentar a necessidade de climatização.
