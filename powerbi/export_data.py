"""Exports the Power BI dataset from BigQuery to CSV files in powerbi/data/.

Run from the project root:  python powerbi/export_data.py
Each SQL file in powerbi/sql/ becomes one CSV with the same name.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.data import bq_client  # noqa: E402

SQL_DIR = Path(__file__).parent / "sql"
OUT_DIR = Path(__file__).parent / "data"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    client = bq_client()
    for sql_file in sorted(SQL_DIR.glob("*.sql")):
        df = client.query(sql_file.read_text(encoding="utf-8")).to_dataframe()
        # BigQuery returns counting stats as FLOAT64; write whole-number columns as integers
        for c in df.select_dtypes("float").columns:
            s = df[c].dropna()
            if len(s) and (s == s.round()).all() and not c.endswith(("_pct", "minutes", "possessions")):
                df[c] = df[c].astype("Int64")
        out = OUT_DIR / f"{sql_file.stem}.csv"
        df.to_csv(out, index=False, encoding="utf-8")
        print(f"{sql_file.stem:22s} {len(df):>8,} rows -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
