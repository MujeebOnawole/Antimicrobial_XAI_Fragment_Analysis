import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd
df = pd.read_csv(r'C:\Users\uqaonawo\OneDrive - The University of Queensland\Documents\Codes_Repo\ECDB_EU\New\clean_validation_sets\S_aureus_ECBD_predictions.csv', nrows=5, low_memory=False)
for c in df.columns:
    print(f"{c} | {df[c].iloc[0]}")
print(f"\nTotal columns: {len(df.columns)}")
