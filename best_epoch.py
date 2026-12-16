import sys
import pandas as pd
from config import RUNS

run = sys.argv[1] if len(sys.argv) > 1 else "d1_ir"
df = pd.read_csv(RUNS / run / "results.csv")
df.columns = df.columns.str.strip()
m50, m5095 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
df["fitness"] = 0.1 * df[m50] + 0.9 * df[m5095]
b = df.loc[df.fitness.idxmax()]
print(f"{run}: {len(df)} epochs done")
print(f"best epoch = {int(b.epoch)} | mAP50 = {b[m50]:.4f} | mAP50-95 = {b[m5095]:.4f} | "
      f"P = {b['metrics/precision(B)']:.4f} | R = {b['metrics/recall(B)']:.4f}")
print(df[["epoch", m50, m5095]].tail(5).to_string(index=False))