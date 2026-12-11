# Ecommerce Experimentation Lab

[![Experiment Pipeline CI](https://github.com/timcreer1/ecommerce-experimentation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/timcreer1/ecommerce-experimentation-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Licence](https://img.shields.io/badge/License-MIT-green.svg)
[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live_Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://ecommerce-experimentation-lab.streamlit.app/)


**Randomised experimentation | Applied statistics | Commercial decision intelligence**

An end-to-end experimentation analytics platform evaluating the incremental impact of ecommerce email marketing campaigns on purchase conversion, customer engagement and revenue.

The project combines DuckDB SQL, Python statistical analysis, automated validation, reproducible analytical pipelines and an interactive Streamlit decision-support application.

## Business problem

Which email marketing campaign generates the greatest incremental customer value, and under what commercial conditions should it be prioritised?

The analysis evaluates treatment effectiveness, experimental reliability, customer heterogeneity and commercial viability using a historical randomised experiment involving 64,000 customer records.

## Key findings

| Metric | Control | Men's email | Women's email |
|---|---:|---:|---:|
| Customers | 21,306 | 21,307 | 21,387 |
| Purchasers | 122 | 267 | 189 |
| Conversion rate | 0.573% | 1.253% | 0.884% |
| Relative conversion uplift | — | +118.8% | +54.3% |
| Revenue per customer | $0.653 | $1.423 | $1.077 |
| Incremental revenue per customer | — | $0.770 | $0.424 |

Both campaigns significantly improved purchase conversion relative to control following Holm multiple comparison correction.

The men's email campaign is the preferred candidate for a further controlled evaluation.

### Commercial decision

Under a hypothetical scenario of 100,000 eligible customers, a 50% contribution margin, $0.10 campaign cost per customer and zero fixed costs:

| Commercial metric | Men's email | Women's email |
|---|---:|---:|
| Incremental purchasers | 681 | 311 |
| Incremental revenue | $76,983 | $42,441 |
| Net incremental contribution | $28,491 | $11,221 |
| Individual 95% contribution interval | $14,701 to $42,959 | -$1,725 to $24,253 |
| Campaign ROI | 284.9% | 112.2% |
| Break-even cost/customer | $0.385 | $0.212 |

These estimates are hypothetical commercial projections, not realised historical profits.

## Interactive application

The Streamlit application translates statistical results into an interactive decision-support platform.

| Section | Functionality |
|---|---|
| Executive overview | Campaign performance, recommendation and uncertainty |
| Experiment health | Allocation checks, SRM and covariate balance |
| Statistical inference | Effect sizes, confidence intervals and adjusted p-values |
| Advanced experimentation | Bootstrap, CUPED, heterogeneity and sequential testing |
| Commercial simulator | Interactive contribution, ROI, waterfall and sensitivity analysis |

## Analytical highlights

- Retrospective experiment design, statistical power and minimum detectable effect analysis.
- Independent SQL and Python reconciliation of treatment metrics and covariate balance.
- Intent-to-treat estimation using two-proportion tests, Newcombe intervals and Welch inference.
- Arm-stratified bootstrap inference using 10,000 iterations.
- CUPED adjustment with HC2 robust standard errors.
- Exploratory treatment-by-segment interaction testing with Holm correction.
- Monte Carlo simulation of 40,000 experiments across null and positive-effect scenarios.
- Commercial sensitivity analysis incorporating statistical uncertainty.

### Advanced experimentation findings

- Bootstrap and Welch revenue confidence intervals closely agreed despite highly skewed customer spending.
- Historical spending provided less than 0.5% estimated variance reduction through CUPED.
- None of the 12 exploratory interaction tests remained significant after Holm correction.
- Unadjusted repeated testing increased simulated false-positive risk from 4.95% to 19.26%.

## Architecture

```mermaid
flowchart TD
    A[Public Hillstrom dataset] --> B[Checksum and schema validation]
    B --> C[Processed Parquet dataset]
    C --> D[DuckDB SQL analysis]
    C --> E[Python statistical inference]
    D --> F[SQL and Python reconciliation]
    E --> G[Robustness and interaction testing]
    F --> H[Validated analytical outputs]
    G --> H
    G --> I[Commercial scenario analysis]
    I --> H
    H --> J[Streamlit application]
    H --> K[Executive decision memo]
    L[Pytest and GitHub Actions] -.-> B
    L -.-> E
    L -.-> J
```

## Technology stack

| Layer | Technologies |
|---|---|
| Data processing | Python, pandas, NumPy, PyArrow |
| Analytical SQL | DuckDB |
| Statistical analysis | SciPy, statsmodels |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Application | Streamlit |
| Quality assurance | pytest, Streamlit AppTest |
| Continuous integration | GitHub Actions |
| Version control | Git |

## Repository structure

```text
ecommerce-experimentation-lab/
├── app/                 Interactive Streamlit application
├── config/              Experiment and commercial assumptions
├── docs/                Methodology and decision documentation
├── notebooks/           Exploratory and statistical analysis
├── scripts/             Automated analytical pipeline
├── sql/                 Analytical SQL queries
├── src/                 Reusable analytical modules
├── tests/               Automated quality and regression tests
├── .github/workflows/   CI configuration
├── .streamlit/          Application theme
├── cloud_app.py         Cloud deployment entry point
└── requirements.txt    Pinned direct dependencies
```

## Reproduce the project

Python 3.12 is recommended.

```bash
git clone https://github.com/timcreer1/ecommerce-experimentation-lab.git
cd ecommerce-experimentation-lab

python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Download the dataset, verify its checksum and execute the full analytical pipeline:

```bash
python -m scripts.run_analysis --download
```

Launch the dashboard:

```bash
python -m streamlit run app/streamlit_app.py
```

Alternatively, launch the cloud entry point, which automatically initialises the pipeline:

```bash
python -m streamlit run cloud_app.py
```

### Automated testing

```bash
python -m pytest tests/ -v

RUN_PIPELINE_INTEGRATION=1 python -m pytest tests/ -v
```

The integration tests execute the pipeline in an isolated directory and validate historical analytical results without relying on existing notebook outputs.

## Documentation

- [Executive decision memo](docs/executive_decision_memo.md)
- [Experiment design](docs/experiment_design.md)
- [Statistical methodology](docs/methodology.md)
- [Data dictionary](docs/data_dictionary.md)

## Data source and limitations

The project uses the public Hillstrom MineThatData email marketing experiment, comprising three randomised groups and a 14-day outcome window.

The pipeline retrieves a versioned-by-checksum copy of the dataset from the scikit-uplift dataset mirror.

This is a retrospective analysis, not a newly conducted experiment. Original customer identifiers, detailed exposure timestamps, actual campaign costs and long-term customer outcomes are unavailable.

Commercial estimates depend on hypothetical assumptions, while subgroup and sequential simulation findings should not be interpreted as validated targeting policies or historical monitoring results.

## Related project

[GA4 Funnel Intelligence & Decision Support](https://github.com/timcreer1/GA4_Funnel_Intelligence_Decision_Support) — complementary ecommerce analytics project covering funnel diagnostics, customer behaviour and purchase propensity modelling.

## Author

Tim Creer

Master of Data Science — Machine Learning, University of Sydney

[GitHub](https://github.com/timcreer1)



