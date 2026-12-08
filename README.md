# Gold & Geopolitics: Can News Predict Gold?

### An interactive machine-learning research dashboard exploring the relationship between gold prices, macroeconomic indicators and geopolitical events.
<p align="center">
  <img src="assets/dashboard-overview.png"
       alt="Gold and Geopolitics Dashboard"
       width="100%">
</p>

Can geopolitical tensions help predict gold price movements? Does adding news data improve machine-learning forecasts, or do traditional market indicators perform just as well?

This project investigates these questions through a data pipeline, predictive models, statistical evaluation and an interactive Streamlit dashboard.

## Project Overview

Gold prices are influenced by multiple factors, including market trends, economic conditions and geopolitical uncertainty. This project explores whether combining financial indicators with geopolitical news can improve predictions of gold-market behaviour.

The dashboard brings together historical research findings and live market information, allowing users to explore price movements, macroeconomic indicators, geopolitical news coverage and model predictions.

## Key Features

- **Live Market Monitoring:** Explore gold futures, the US Dollar Index, VIX, Brent crude and S&P 500 data.
- **Macroeconomic Analysis:** Incorporate the 10-year US Treasury Inflation-Protected Securities (TIPS) real yield from FRED.
- **Geopolitical News Tracking:** Monitor news coverage across four geopolitical hotspots using GDELT.
- **Machine Learning Forecasts:** Estimate next-day gold price direction and expected daily trading range.
- **Research Dashboard:** Explore model comparisons, statistical tests, event studies and feature contributions.
- **Interactive Visualisation:** Examine financial trends and research findings through Streamlit and Plotly.

## Research Methodology

### 1. Data Collection

The project combines multiple data sources:

| Source | Data |
|---|---|
| Yahoo Finance | Gold futures and financial market indicators |
| FRED | 10-year US real yield |
| GDELT | Geopolitical news and event coverage |
| Google BigQuery | Historical GDELT Events data used in research |

### 2. Feature Engineering

Financial and macroeconomic features include:

- Historical returns and lagged returns
- Rolling volatility
- Moving-average ratios
- RSI and MACD
- VIX changes and real-yield changes
- Dollar, oil and S&P 500 returns
- Geopolitical news indicators

Features are constructed using information available at the prediction date, with next-day market outcomes as prediction targets.

### 3. Predictive Modelling

The research compares different approaches:

- Logistic Regression for next-day gold price direction.
- Gradient Boosting as an alternative classification model.
- Ridge Regression for volatility-range estimation.
- Gradient Boosting for volatility forecasting.
- HAR (Heterogeneous Autoregressive) models as a volatility benchmark.

### 4. Evaluation Strategy

To reduce the risk of overly optimistic results, the research uses:

- Walk-forward validation across 2019–2024.
- Historical training windows that use only earlier observations.
- A one-day embargo in model training.
- Statistical comparisons against baseline models.
- Event studies examining gold-price behaviour following geopolitical news spikes.

**Out-of-sample testing:** The 2025–2026 period is reserved for a separate final evaluation and is not used to train the dashboard's models.

## Research Findings

The results are not simply a story of successful prediction. They also reveal the limitations of using geopolitical news as a forecasting signal.

**Gold price direction:** The best tested configuration, Logistic Regression using price and macroeconomic features, achieved 53.6% accuracy. This did not outperform the 54.3% always-up baseline.

**Volatility forecasting:** Recent volatility provided useful predictive information about the following day's trading range. The cleaned-data HAR Ridge model achieved an R² of approximately 0.45 against the average benchmark.

**Geopolitical news:** GDELT conflict-coverage indicators showed substantial increases during five selected geopolitical events.

**Event studies:** Across approximately 41–48 news spikes per hotspot, subsequent gold-price movements were not statistically distinguishable from ordinary market behaviour.

These findings highlight an important research question: geopolitical news may capture real-world uncertainty without necessarily providing reliable short-term predictive power.

## Technology Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Financial Data:** yfinance, FRED
- **News Data:** GDELT, Google BigQuery
- **Visualisation:** Plotly
- **Dashboard:** Streamlit
- **Statistical Evaluation:** Walk-forward validation, event studies and statistical significance testing

## Project Structure

```text
gold-dashboard-main/
│
├── app.py                 # Streamlit dashboard
├── live_data.py           # Live market and news data access
├── modeling.py            # Model training and forecasting
├── results_data.py        # Research results and evaluation tables
├── gold_pipeline.py       # Data collection and feature engineering
├── requirements.txt       # Python dependencies
│
└── data/
    ├── README.txt
    ├── news_features.csv  # Optional historical news features
    └── event_study.png    # Optional event-study visualisation
```

## Run Locally

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd gold-dashboard-main
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Launch the dashboard**

```bash
streamlit run app.py
```

The dashboard retrieves live market and news information when available. Optional research files can be placed in the `data/` directory to enable additional historical visualisations.

## Research Scope and Limitations

This project is an experimental research prototype, not a production trading system.

- Historical results do not guarantee future performance.
- Geopolitical news indicators are not direct measures of geopolitical risk.
- Live data availability depends on external providers.
- The 2025–2026 final evaluation remains separate from model training.
- Forecasts should not be interpreted as investment recommendations.

## Author

**Mir Fawad Ul Haq**

BS Software Engineering | AI & Machine Learning | Data Science Research

Interested in predictive modelling, intelligent systems, financial data analysis and applied machine learning.

---

*This repository is intended for educational and research purposes only. It does not provide financial advice.*
