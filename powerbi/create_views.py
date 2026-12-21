"""Creates one BigQuery view per report query (nba_analytics.pbi_<name>).

Power BI reads these views through its Google BigQuery connector, so a refresh in
Power BI Desktop always pulls the latest data. Re-run after changing powerbi/sql/*.sql:
    python powerbi/create_views.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.data import bq_client  # noqa: E402

PROJECT, DATASET = "nba-analytics-503718", "nba_analytics"
SQL_DIR = Path(__file__).parent / "sql"


def main():
    client = bq_client()
    for sql_file in sorted(SQL_DIR.glob("*.sql")):
        sql = sql_file.read_text(encoding="utf-8").strip().rstrip(";")
        view = f"`{PROJECT}.{DATASET}.pbi_{sql_file.stem}`"
        client.query(f"CREATE OR REPLACE VIEW {view} AS\n{sql}").result()
        print("created", view)


if __name__ == "__main__":
    main()
