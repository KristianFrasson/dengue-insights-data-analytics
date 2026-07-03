# Dengue Insights Data Analytics

> Um pipeline de Ciência de Dados para investigar onde está o "furo no balde" da dengue nas capitais brasileiras.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-project-261230?style=for-the-badge)](https://docs.astral.sh/uv/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Kristian%20Frasson-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kristianfrasson/)

## A pergunta

A dengue não cresce apenas porque chove. O problema aparece quando **clima, memória epidemiológica, pressão urbana e infraestrutura vulnerável** se combinam no tempo.

Este projeto pergunta:

**quais fatores ajudam a prever a próxima semana de casos e quais fatores ajudam a explicar o "furo no balde" que impede a curva de contágio de baixar?**

## Recorte do estudo

- **Território:** 27 capitais brasileiras.
- **Período:** 2022 a 2026 parcial.
- **Última semana analisada:** semana iniciada em `2026-06-21`.
- **Última semana com alvo futuro observado:** semana iniciada em `2026-06-14`.
- **Alvo principal:** `casos_next_week`, isto é, casos notificados de dengue na semana seguinte.
- **Tipo de problema:** Regressão.

## Fontes de dados

O pipeline não depende de planilhas baixadas manualmente. Ele coleta e consolida dados por APIs públicas:

- **InfoDengue / Fiocruz-FGV:** casos, Rt, incidência e alertas epidemiológicos.
- **IBGE SIDRA:** densidade, saneamento, coleta de lixo, vulnerabilidade demográfica, educação, entorno urbano e áreas urbanizadas.
- **Open-Meteo Historical:** temperatura, umidade, chuva diária e variáveis climáticas derivadas.

## Pipeline

```mermaid
flowchart LR
    A[APIs públicas] --> B[Ingestão JSON]
    B --> C[SQLite local]
    C --> D[Dataset semanal por capital]
    D --> E[EDA e gráficos]
    E --> F[Modelos de regressão]
    F --> G[Slides e resultados]
```

O script principal está em [`src/dengue_pipeline.py`](src/dengue_pipeline.py). Ele executa a coleta, grava um banco SQLite intermediário local, monta o CSV final, gera gráficos e compara cenários de modelagem.

## Principais achados

- **Memória epidemiológica prevê bem:** o número de casos da semana anterior continua sendo o maior sinal operacional para a semana seguinte.
- **Clima explica o disparo:** chuva acumulada, calor e combinações como índice calor-chuva aparecem como fatores relevantes quando removemos a memória forte.
- **Pressão urbana importa:** capitais mais densas e urbanizadas tendem a acelerar surtos quando a transmissão já começou.
- **Saneamento e vulnerabilidade sustentam o problema:** infraestrutura precária não necessariamente dispara sozinha o surto, mas ajuda a explicar por que algumas cidades têm mais dificuldade de achatar a curva.

## Resultados dos modelos

| Cenário | RMSE | MAE | R² | Leitura |
| --- | ---: | ---: | ---: | --- |
| Baseline atual | 523.83 | 213.22 | 0.307 | Melhor desempenho preditivo nesta janela. |
| Operacional enriquecido | 768.98 | 258.37 | -0.493 | Mais variáveis, mas maior ruído no corte 2022-2026 parcial. |
| Explicativo sem memória forte | 1990.49 | 605.01 | -9.004 | Pior para prever, melhor para revelar clima, pressão urbana e vulnerabilidade. |

![Comparação dos modelos](reports/figures/model_comparison_metrics.png)

## Visualizações

### Capitais mais afetadas

![Casos acumulados por capital](reports/figures/bar_cases_by_city.png)

### Relação entre casos reais e previstos

![Casos reais vs previstos](reports/figures/real_vs_predicted.png)

### Famílias de indexadores

![Importância das famílias de variáveis](reports/figures/feature_family_importance.png)

### Chuva com defasagem temporal

![Chuva com lag e casos](reports/figures/scatter_rain_lag_cases.png)

## Como reproduzir

Instale as dependências:

```powershell
uv sync
```

Execute o pipeline:

```powershell
uv run python src/dengue_pipeline.py
```

Rode os testes:

```powershell
uv run pytest
```

Verifique o lint:

```powershell
uv run ruff check
```

## Estrutura publicada

```text
src/                         # pipeline ETL, EDA e ML
tests/                       # testes unitários do pipeline
data/processed/              # dataset final consolidado
reports/figures/             # gráficos finais
reports/tables/              # métricas, importâncias e resumo do pipeline
reports/slides/              # apresentação ABNT em PowerPoint
```

O banco SQLite (`data/dengue.db`) é gerado localmente e não é versionado, porque é um artefato intermediário reproduzível.

## Slides

A apresentação final em formato acadêmico está disponível em:

[`reports/slides/apresentacao_dengue_abnt.pptx`](reports/slides/apresentacao_dengue_abnt.pptx)

Também vou compartilhar os slides e a leitura do projeto no LinkedIn:

[![LinkedIn](https://img.shields.io/badge/Ver%20post%20no%20LinkedIn-Kristian%20Frasson-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kristianfrasson/)

## Licença

Este projeto está publicado sob a licença MIT. Os dados utilizados vêm de fontes públicas citadas acima e são consolidados aqui para fins educacionais e analíticos.
