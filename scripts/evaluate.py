import pandas as pd
from sklearn.metrics import classification_report

logs = pd.read_csv("logs/conversas.csv")
test = pd.read_csv("data/rotulos_teste.csv")

df = logs.merge(test, on="text", how="inner")
print(classification_report(df["true_intent"], df["intent"]))
df.to_csv("logs/metricas.csv", index=False)
