import os
import re
import pandas as pd
import sys

# Put the parent directory path into sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# Read information from an xlsx file
df = pd.read_excel("ogbg-molclintox_finetune_pretrain.xlsx")

# Convert to floating-point numbers
numeric_cols = ["highest_valid", "final_train", "final_test", "highest_train"]
df = df.apply(pd.to_numeric)

# Calculate parameter corelations
corr_matrix = df.corr()
corr_matrix.to_excel("ogbg-molclintox_finetune_pretrain_corr.xlsx")

# Grouping was based on LR, gamma, dropout, num_layers, batch_size, and the mean and standard deviation were calculated
grouped = df.groupby(["lr",  "dropout", "num_layers", "hidden_channels", "batch_size" ])

avg_df = grouped[numeric_cols].mean().rename(columns={col: f"{col}_avg" for col in numeric_cols})
std_df = grouped[numeric_cols].std().rename(columns={col: f"{col}_sdev" for col in numeric_cols})

result_df = pd.concat([avg_df, std_df], axis=1)

# Export as an Excel file
result_df.to_excel("ogbg-molclintox_finetune_pretrain_summary.xlsx")

# Find the parameters of the 20 most final_test_avg experiments: the classification task
best_params = result_df.sort_values(by="final_test_avg", ascending=False).head(20)
best_params.to_excel("ogbg-molclintox_finetune_pretrain_best_params.xlsx")