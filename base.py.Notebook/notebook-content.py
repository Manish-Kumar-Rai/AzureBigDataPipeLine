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

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from tabulate import tabulate
import warnings
import os

warnings.filterwarnings("ignore")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
