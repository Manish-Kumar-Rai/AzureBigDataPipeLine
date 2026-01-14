# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse": "16401704-5fc4-4107-908c-2ce7a2e31581",
# META       "default_lakehouse_name": "CostOptimizedLakehouse",
# META       "default_lakehouse_workspace_id": "58bda67a-2e89-4667-8ebb-aac64d67730c",
# META       "known_lakehouses": [
# META         {
# META           "id": "16401704-5fc4-4107-908c-2ce7a2e31581"
# META         }
# META       ]
# META     }
# META   }
# META }

# CELL ********************

!pip install tabulate

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from tabulate import tabulate
import warnings
import os
import textwrap
from notebookutils import mssparkutils
warnings.filterwarnings("ignore")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

data = pd.read_csv('abfss://AzureBigDataPipeline@onelake.dfs.fabric.microsoft.com/CostOptimizedLakehouse.Lakehouse/Files/cost-analysis.csv', parse_dates=['UsageDate'], index_col='UsageDate')

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

monthly_costs = data.groupby('ServiceName')['CostUSD'].resample('M').sum().unstack(level=0)
monthly_costs.fillna(0, inplace=True)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## OVERALL PLOTS:

# CELL ********************

ONELAKE_GRAPH_PATH = (
    "abfss://AzureBigDataPipeline@onelake.dfs.fabric.microsoft.com/"
    "CostOptimizedLakehouse.Lakehouse/Files/graph"
)

def save_plot_to_onelake(local_path: str, filename: str):
    """
    Save a local file (e.g., matplotlib image) to OneLake graph folder.

    Parameters:
    - local_path: Local file path (e.g., /tmp/plot.jpeg)
    - filename: Target filename in OneLake (e.g., total_cost_timeseries.jpeg)
    """
    onelake_file_path = f"{ONELAKE_GRAPH_PATH}/{filename}"
    mssparkutils.fs.cp(f"file:{local_path}", onelake_file_path)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# 1) Overall total cost over time

path = "/tmp/total_cost_timeseries.jpeg"

plt.figure(figsize=(10, 4))
monthly_costs.sum(axis=1).plot()
plt.title("Total Cost Across All Services (Monthly)")
plt.xlabel("Date")
plt.ylabel("Total Cost (USD)")
plt.grid(True)
plt.tight_layout()
plt.savefig(path, dpi=300, bbox_inches='tight')
plt.show()
plt.close()

save_plot_to_onelake(path,"total_cost_timeseries.jpeg")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# 2) Heatmap of correlation between services 
path = "/tmp/correlation_heatmap.jpeg"

if monthly_costs.shape[1] > 1:
    plt.figure(figsize=(10, 8))
    corr = monthly_costs.corr()
    im = plt.imshow(corr, aspect='auto')
    plt.colorbar(im)
    plt.xticks(ticks=np.arange(len(corr.columns)), labels=corr.columns, rotation=90)
    plt.yticks(ticks=np.arange(len(corr.index)), labels=corr.index)
    plt.title("Correlation heatmap between services (monthly cost)")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

    save_plot_to_onelake(path,"correlation_heatmap.jpeg")
else:
    corr = None

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ----------------- ADF TEST FOR STATIONARITY -----------------
stationary_results = {}

for column in monthly_costs.columns:
    series = monthly_costs[column].dropna()
    if series.nunique() <= 1:
        stationary_results[column] = {
            'ADF Statistic': np.nan,
            'p-value': 0.0,
            'Critical Values': {}
        }
        continue

    result = adfuller(series)
    stationary_results[column] = {
        'ADF Statistic': float(result[0]),
        'p-value': float(result[1]),
        'Critical Values': {k: float(v) for k, v in result[4].items()}
    }

results_df = pd.DataFrame.from_dict(stationary_results, orient='index')
print(tabulate(results_df, headers='keys', tablefmt='fancy_grid'))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

ONELAKE_REPORT_PATH = (
    "abfss://AzureBigDataPipeline@onelake.dfs.fabric.microsoft.com/"
    "CostOptimizedLakehouse.Lakehouse/Files/report"
)

def save_df_to_onelake_csv(df, filename: str):
    local_path = f"/tmp/{filename}"
    df.to_csv(local_path, index=False)
    mssparkutils.fs.cp(
        f"file:{local_path}",
        f"{ONELAKE_REPORT_PATH}/{filename}",
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Save stationarity table to CSV

local_csv_path = "/tmp/stationarity_results.csv"
results_df.to_csv(local_csv_path, index=False)

save_df_to_onelake_csv(results_df,"stationarity_results.csv")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## CLASSIFY SERIES:

# CELL ********************

classification = {
    col: ("Stationary" if stationary_results[col]['p-value'] < 0.05 else "Non-Stationary")
    for col in stationary_results
}

classification_df = pd.DataFrame.from_dict(classification, orient='index', columns=['Stationarity'])
print(tabulate(classification_df, headers='keys', tablefmt='fancy_grid'))

local_csv_path = "/tmp/stationarity_classification.csv"
classification_df.to_csv(local_csv_path, index=False)

save_df_to_onelake_csv(classification_df,"stationarity_classification.csv")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## DIFFERENCING UNTIL STATIONARY:

# CELL ********************

differences_needed = {}

orig_series_map = {}
for column in monthly_costs.columns:
    orig_series = monthly_costs[column].dropna()
    orig_series_map[column] = orig_series

    p_value = stationary_results[column]['p-value']

    if p_value < 0.05:
        differences_needed[column] = 0
        continue  #  stationary


    differenced_series = orig_series.diff().dropna()
    diff_count = 1
    max_diff = 3
    stationary_found = False

    while diff_count <= max_diff and len(differenced_series) > 3:
        try:
            result = adfuller(differenced_series)
            if result[1] < 0.05:
                differences_needed[column] = diff_count
                stationary_found = True
                break
        except Exception:
            pass

        differenced_series = differenced_series.diff().dropna()
        diff_count += 1

    if not stationary_found:

        differences_needed[column] = diff_count if diff_count <= max_diff else max_diff


diff_df = pd.DataFrame.from_dict(differences_needed, orient='index',
                                 columns=['Order of Differencing'])
print(tabulate(diff_df, headers='keys', tablefmt='fancy_grid'))


local_csv_path = "/tmp/differencing_needed.csv"
diff_df.to_csv(local_csv_path, index=False)

save_df_to_onelake_csv(classification_df,"differencing_needed.csv")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def sanitize_filename(name: str) -> str:

    import re

    safe = re.sub(r'[^A-Za-z0-9_\-]+', '_', name)
    return safe.strip('_')

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## PLOT ACF & PACF (SAVE IMAGES):

# CELL ********************

plot_num = 1
acfpacf_paths = {}

for column in monthly_costs.columns:
    series_to_plot = orig_series_map[column]

    d = differences_needed.get(column, 0)
    if d > 0:
        series_for_ac = orig_series_map[column].diff().dropna()
        for _ in range(1, d):
            series_for_ac = series_for_ac.diff().dropna()
    else:
        series_for_ac = series_to_plot

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    try:
        plot_acf(series_for_ac, ax=ax[0], lags=20, zero=False)
    except Exception:
        ax[0].text(0.5, 0.5, 'ACF failed', horizontalalignment='center', verticalalignment='center')
    try:
        plot_pacf(series_for_ac, ax=ax[1], lags=10, method='ywm')
    except Exception:
        ax[1].text(0.5, 0.5, 'PACF failed', horizontalalignment='center', verticalalignment='center')

    ax[0].set_title(f'ACF - {column} (d={d})')
    ax[1].set_title(f'PACF - {column} (d={d})')
    fig.tight_layout()
    filename = f"{plot_num}_acf_pacf_{sanitize_filename(column)}.jpeg"
    local_path = f"/tmp/{filename}"
    plt.savefig(local_path, dpi=300, bbox_inches='tight')
    plt.close()
    acfpacf_paths[column] = local_path
    save_plot_to_onelake(local_path, filename)
    plot_num += 1  

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## ARIMA FORECAST:

# CELL ********************

def save_text_to_onelake(local_path: str, filename: str):

    mssparkutils.fs.cp(
        f"file:{local_path}",
        f"{ONELAKE_REPORT_PATH}/{filename}",
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

#  ARIMA with p=1,q=1  
forecasted_values = {}
model_summaries = {}

forecast_horizon = 6  # months

for column in monthly_costs.columns:
    series = orig_series_map[column]
    d = differences_needed.get(column, 0)
    # If series is constant or too short, skip
    if series.nunique() <= 1 or len(series) < 6:
        print(f"Skipping ARIMA for {column} (constant or too short).")
        continue
    try:
        model = ARIMA(series, order=(1, d, 1))
        model_fit = model.fit()

        last_timestamp = series.index[-1]
        future_index = pd.date_range(start=last_timestamp + pd.offsets.MonthBegin(1),
                                     periods=forecast_horizon, freq='M')
        forecast = model_fit.forecast(steps=forecast_horizon)
        forecast.index = future_index
        forecasted_values[column] = forecast
        model_summaries[column] = {
            'order': (1, d, 1),
            'aic': float(model_fit.aic) if hasattr(model_fit, 'aic') else None,
            'summary': str(model_fit.summary())
        }
    except Exception as e:

        try:
            model = ARIMA(series, order=(0, d, 0))
            model_fit = model.fit()
            last_timestamp = series.index[-1]
            future_index = pd.date_range(start=last_timestamp + pd.offsets.MonthBegin(1),
                                         periods=forecast_horizon, freq='M')
            forecast = model_fit.forecast(steps=forecast_horizon)
            forecast.index = future_index
            forecasted_values[column] = forecast
            model_summaries[column] = {
                'order': (0, d, 0),
                'aic': float(model_fit.aic) if hasattr(model_fit, 'aic') else None,
                'summary': str(model_fit.summary())
            }
        except Exception as e2:
            print(f"ARIMA failed for: {column}. Errors: {e} ; {e2}")


if forecasted_values:
    forecast_df = pd.DataFrame.from_dict(forecasted_values)
else:
    forecast_df = pd.DataFrame()

local_txt_path = "/tmp/model_summaries.txt"

with open(local_txt_path, 'w', encoding='utf-8') as fh:
    for col, meta in model_summaries.items():
        fh.write(f"Service: {col}\n")
        fh.write(f"Order: {meta.get('order')}\n")
        fh.write(f"AIC: {meta.get('aic')}\n")
        fh.write("-" * 80 + "\n\n")

save_text_to_onelake(local_txt_path, "model_summaries.txt")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## FORECAST PLOTS (SAVE IMAGES):

# CELL ********************

forecast_plot_paths = {}
for column, forecast_series in forecasted_values.items():
    plt.figure(figsize=(10, 4))
    series = orig_series_map[column]
    plt.plot(series.index, series.values, label='Actual', marker='o')
    plt.plot(forecast_series.index, forecast_series.values, label='Forecast', marker='o', linestyle='--')
    plt.title(f'Forecast for {column} (next {forecast_horizon} months)')
    plt.xlabel('Date')
    plt.ylabel('Cost (USD)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    filename = f"{plot_num}_forecast_{sanitize_filename(column)}.jpeg"
    local_path = f"/tmp/{filename}"
    plt.savefig(local_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    forecast_plot_paths[column] = local_path
    save_plot_to_onelake(local_path, filename)
    plot_num += 1 

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## SAVE INDIVIDUAL TIMESERIES PLOTS:

# CELL ********************

timeseries_plot_paths = {}
for column in monthly_costs.columns:
    plt.figure(figsize=(10, 4))
    series = orig_series_map[column]
    plt.plot(series.index, series.values, label=f'{column} (Monthly)', marker='o')
    plt.title(f'Monthly cost - {column}')
    plt.xlabel('Date')
    plt.ylabel('Cost (USD)')
    plt.grid(True)
    plt.legend()
    filename = f"{plot_num}_timeseries_{sanitize_filename(column)}.jpeg"
    local_path = f"/tmp/{filename}"
    plt.tight_layout()
    plt.savefig(local_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    timeseries_plot_paths[column] = local_path
    save_plot_to_onelake(local_path, filename)
    plot_num += 1   
    

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## SIMPLE PIPELINE DIAGRAM (MATPLOTLIB):

# CELL ********************

def draw_pipeline_diagram(save_path='/tmp/pipeline_diagram.jpeg'):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')

    boxes = [
        ("Identify Data Sources\n(user interactions, errors, system events)", (0.02, 0.55, 0.2, 0.35)),
        ("Ingestion Layer\n(Azure Data Factory - batch)", (0.28, 0.55, 0.2, 0.35)),
        ("Raw Storage\n(Low-cost: ADLS Gen2 - raw zone)", (0.54, 0.55, 0.2, 0.35)),
        ("Transform (Serverless)\nDatabricks Jobs / Synapse Serverless / ADF Data Flows", (0.02, 0.05, 0.4, 0.35)),
        ("Curated Storage\nData Lake (curated) / Azure SQL (Basic) / Synapse Dedicated", (0.46, 0.05, 0.4, 0.35)),
    ]

    for text, (x, y, w, h) in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=True, edgecolor='black', facecolor='#ddddff', lw=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, textwrap.fill(text, 30), ha='center', va='center', fontsize=9)

    arrow_props = dict(arrowstyle="->", linewidth=1.5)
    ax.annotate('', xy=(0.26, 0.7), xytext=(0.28, 0.7), arrowprops=arrow_props)
    ax.annotate('', xy=(0.5, 0.7), xytext=(0.54, 0.7), arrowprops=arrow_props)
    ax.annotate('', xy=(0.22, 0.35), xytext=(0.34, 0.35), arrowprops=arrow_props)
    ax.annotate('', xy=(0.42, 0.25), xytext=(0.46, 0.25), arrowprops=arrow_props)

    ax.set_title("Cost-Efficient Cloud Data Pipeline (Azure) - Overview")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    save_plot_to_onelake(local_path, "pipeline_diagram.jpeg")
    plt.close()

draw_pipeline_diagram()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def sanitize_path_for_md(p): 
    return p.replace('\\', '/')

report_lines = []
report_lines.append("# Cost Analysis & Forecast Report\n")
report_lines.append("This report includes stationarity tests, differencing decisions, ACF/PACF plots, forecasts, and a suggested Azure cost-efficient data pipeline.\n")

# Stationarity summary table in markdown
report_lines.append("## Stationarity Results\n")
report_lines.append(results_df.to_markdown() + "\n")

report_lines.append("## Differencing Needed\n")
report_lines.append(diff_df.to_markdown() + "\n")

# Add links to generated images
report_lines.append("## Generated Plots\n")
report_lines.append("### Overall")
report_lines.append(f"- Total cost timeseries: ![]({sanitize_path_for_md('/tmp/total_cost_timeseries.jpeg')})")
if corr is not None:
    report_lines.append(f"- Correlation heatmap: ![]({sanitize_path_for_md('/tmp/correlation_heatmap.jpeg')})")

report_lines.append("\n### Per service ACF/PACF & Time Series & Forecasts")
for col in monthly_costs.columns:
    report_lines.append(f"#### {col}")
    if col in acfpacf_paths:
        report_lines.append(f"- ACF/PACF: ![]({sanitize_path_for_md(acfpacf_paths[col])})")
    if col in timeseries_plot_paths:
        report_lines.append(f"- Time series: ![]({sanitize_path_for_md(timeseries_plot_paths[col])})")
    if col in forecast_plot_paths:
        report_lines.append(f"- Forecast: ![]({sanitize_path_for_md(forecast_plot_paths[col])})")

report_lines.append("\n### Pipeline Diagram")
report_lines.append(f"- Pipeline diagram: ![]({sanitize_path_for_md('/tmp/pipeline_diagram.jpeg')})\n")

# Add Azure pipeline descriptive section (from user text)
report_lines.append("## Cost-Efficient Cloud Data Pipeline on Microsoft Azure (Suggested)\n")
report_lines.append(textwrap.dedent("""
**Identify Data Sources**
- user interactions, errors, and system events

**Choose an Ingestion Layer (Low Cost)**
- Batch ingestion can be performed through Azure Data Factory (ADF)

**Store Raw Data in Low-Cost Storage**
- Use ADLS Gen2 (Data Lake) raw zone to handle massive volumes of incoming data

**Transform Data Using Serverless Compute**
- Azure Databricks (Jobs Cluster) for scheduled jobs
- Azure Synapse Serverless SQL Pool for on-demand SQL transforms
- Data Flows in ADF for low-code ETL and mappings

**Load Clean Data into Curated Storage**
- Data Lake - Curated Zone
- Azure SQL Database (Basic Tier) for small relational workloads
- Synapse Dedicated SQL Pool for analytical workloads (use scale-down strategies)

**Analytics Layer**
- Power BI for visualization and dashboards
- Integration with Synapse Analytics for large-scale analytics

**Right Azure Services for Cost Efficiency**
- Azure Databricks Jobs Cluster (use spot workers and job clusters)
- Use serverless options where possible (Synapse Serverless)
- Use ADF for low-cost batch pipelines and Data Flows for transformation
- Use tiering + lifecycle policies on ADLS to move older data to cool/archive tiers
- Use autoscale, start/stop operations, and reserved instances where relevant
"""))

#  model summary 
report_lines.append("\n## Model Summaries (AIC & Orders)\n")
for col, meta in model_summaries.items():
    report_lines.append(f"### {col}")
    report_lines.append(f"- ARIMA order used: {meta.get('order')}")
    report_lines.append(f"- AIC: {meta.get('aic')}\n")

report_content = "\n".join(report_lines)
local_txt_path = "/tmp/report.md"
with open(local_txt_path, 'w', encoding='utf-8') as f:
    f.write(report_content)

save_text_to_onelake(local_txt_path, "report.md")
print("\nAll plots saved successfully in ./graph/ and report written to ./report/report.md ✔")


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
