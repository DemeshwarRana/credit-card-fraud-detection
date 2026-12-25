"""The sensible PrismaDV suggestions, rewritten in pandas and applied to later rows it never saw."""
from pathlib import Path
import pandas as pd

df = pd.read_csv(Path(__file__).parent.parent / "data" / "creditcard.csv")
i, j = int(len(df) * 0.6), int(len(df) * 0.8)

for name, batch in [("rows 60-80%", df[i:j]), ("rows 80-100%", df[j:])]:
    checks = {
        "Amount, V1 and Class are not empty": batch[["Amount", "V1", "Class"]].notna().all().all(),
        "Amount and V1 are decimal numbers": all(batch[c].dtype.kind == "f" for c in ["Amount", "V1"]),
        "Amount is not negative": (batch.Amount >= 0).all(),
        "Class is 0 or 1": batch.Class.isin([0, 1]).all(),
    }
    print(f"{name} ({len(batch)} rows)")
    for check, passed in checks.items():
        print(f"  {'passed' if passed else 'FAILED'}: {check}")
