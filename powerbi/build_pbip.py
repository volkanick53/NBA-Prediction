"""Generates the Power BI project (PBIP: TMDL semantic model + PBIR report) from code.

Run from the project root after export_data.py:  python powerbi/build_pbip.py
Then open "powerbi/NBA Analytics.pbip" in Power BI Desktop and click Refresh.
"""
import json
import shutil
import uuid
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NAME = "NBA Analytics"
SM = HERE / f"{NAME}.SemanticModel"
RP = HERE / f"{NAME}.Report"
NS = uuid.UUID("5b0c2d1e-7f3a-4c4e-9a51-6d2b8e0f1a77")
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric"
BASE_THEME = HERE / "theme" / "CY24SU10.json"  # copied from the Power BI Desktop install


def tag(*parts):
    return str(uuid.uuid5(NS, "/".join(parts)))


def q(name):
    """Quote a TMDL object name when needed."""
    return name if name.replace("_", "").isalnum() else "'" + name.replace("'", "''") + "'"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# Semantic model
# --------------------------------------------------------------------------------------
TABLES = ["dim_team", "dim_season", "dim_player", "fact_team_games", "fact_player_games",
          "fact_predictions", "data_quality_checks"]

HIDDEN = {"fact_team_games": {"season", "game_date", "team"},
          "fact_player_games": {"season", "game_date", "team", "player_id"},
          "fact_predictions": {"season"}}

FORMATS = {"double": "0.0", "int64": "0", "dateTime": "dd mmm yyyy"}
COLUMN_FORMATS = {("fact_predictions", "confidence"): "0.0%", ("fact_predictions", "home_win_prob"): "0.0%",
                  ("data_quality_checks", "records_checked"): "#,0", ("data_quality_checks", "issue_pct"): "0.000",
                  ("data_quality_checks", "issues"): "#,0"}

# (table, name, DAX, format, folder)
MEASURES = [
    # ---- team / league
    ("fact_team_games", "Games", "DISTINCTCOUNT ( fact_team_games[game_id] )", "#,0", "Team"),
    ("fact_team_games", "Team Games", "COUNTROWS ( fact_team_games )", "#,0", "Team"),
    ("fact_team_games", "Wins", "SUM ( fact_team_games[win] )", "0", "Team"),
    ("fact_team_games", "Losses", "SUM ( fact_team_games[loss] )", "0", "Team"),
    ("fact_team_games", "Win %", "DIVIDE ( [Wins], [Wins] + [Losses] )", "0.0%", "Team"),
    ("fact_team_games", "Record", 'FORMAT ( [Wins], "0" ) & "-" & FORMAT ( [Losses], "0" )', None, "Team"),
    ("fact_team_games", "Home Win %",
     'CALCULATE ( [Win %], fact_team_games[home_away] = "Home" )', "0.0%", "Team"),
    ("fact_team_games", "Points per Game", "DIVIDE ( SUM ( fact_team_games[pts] ), [Team Games] )",
     "0.0", "Team"),
    ("fact_team_games", "Opp Points per Game",
     "DIVIDE ( SUM ( fact_team_games[opp_pts] ), [Team Games] )", "0.0", "Team"),
    ("fact_team_games", "Avg Margin", "AVERAGE ( fact_team_games[margin] )", "+0.0;-0.0;0.0", "Team"),
    ("fact_team_games", "Pace",
     "DIVIDE ( 48 * ( SUM ( fact_team_games[possessions] ) + SUM ( fact_team_games[opp_possessions] ) ) / 2,"
     " SUM ( fact_team_games[game_minutes] ) )", "0.0", "Team"),
    ("fact_team_games", "Offensive Rating",
     "100 * DIVIDE ( SUM ( fact_team_games[pts] ), SUM ( fact_team_games[possessions] ) )", "0.0", "Team"),
    ("fact_team_games", "Defensive Rating",
     "100 * DIVIDE ( SUM ( fact_team_games[opp_pts] ), SUM ( fact_team_games[opp_possessions] ) )",
     "0.0", "Team"),
    ("fact_team_games", "Net Rating", "[Offensive Rating] - [Defensive Rating]", "+0.0;-0.0;0.0", "Team"),
    ("fact_team_games", "eFG %",
     "DIVIDE ( SUM ( fact_team_games[fgm] ) + 0.5 * SUM ( fact_team_games[fg3m] ),"
     " SUM ( fact_team_games[fga] ) )", "0.0%", "Team"),
    ("fact_team_games", "3PA Rate",
     "DIVIDE ( SUM ( fact_team_games[fg3a] ), SUM ( fact_team_games[fga] ) )", "0.0%", "Team"),
    ("fact_team_games", "3P %",
     "DIVIDE ( SUM ( fact_team_games[fg3m] ), SUM ( fact_team_games[fg3a] ) )", "0.0%", "Team"),
    ("fact_team_games", "Turnover %",
     "DIVIDE ( SUM ( fact_team_games[tov] ), SUM ( fact_team_games[possessions] ) )", "0.0%", "Team"),
    ("fact_team_games", "League Pace", "CALCULATE ( [Pace], REMOVEFILTERS ( dim_team ) )", "0.0", "Team"),
    ("fact_team_games", "Pace vs League", "[Pace] - [League Pace]", "+0.0;-0.0;0.0", "Team"),
    ("fact_team_games", "Win % Rank",
     "IF ( HASONEVALUE ( dim_team[team_name] ),"
     " RANKX ( ALLSELECTED ( dim_team[team_name] ), [Win %], , DESC, Dense ) )", "0", "Team"),
    # ---- players
    ("fact_player_games", "Player Games", "COUNTROWS ( fact_player_games )", "#,0", "Player"),
    ("fact_player_games", "Players", "DISTINCTCOUNT ( fact_player_games[player_id] )", "#,0", "Player"),
    ("fact_player_games", "Minutes per Game",
     "DIVIDE ( SUM ( fact_player_games[minutes] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "PPG", "DIVIDE ( SUM ( fact_player_games[pts] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "RPG", "DIVIDE ( SUM ( fact_player_games[trb] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "APG", "DIVIDE ( SUM ( fact_player_games[ast] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "3PM per Game",
     "DIVIDE ( SUM ( fact_player_games[fg3m] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "TS %",
     "DIVIDE ( SUM ( fact_player_games[pts] ),"
     " 2 * ( SUM ( fact_player_games[fga] ) + 0.44 * SUM ( fact_player_games[fta] ) ) )", "0.0%", "Player"),
    ("fact_player_games", "Double-Doubles",
     "COUNTROWS ( FILTER ( fact_player_games,"
     " ( fact_player_games[pts] >= 10 ) + ( fact_player_games[trb] >= 10 ) + ( fact_player_games[ast] >= 10 )"
     " + ( fact_player_games[stl] >= 10 ) + ( fact_player_games[blk] >= 10 ) >= 2 ) ) + 0", "0", "Player"),
    ("fact_player_games", "Steals per Game",
     "DIVIDE ( SUM ( fact_player_games[stl] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "Blocks per Game",
     "DIVIDE ( SUM ( fact_player_games[blk] ), [Player Games] )", "0.0", "Player"),
    ("fact_player_games", "Player FG %",
     "DIVIDE ( SUM ( fact_player_games[fgm] ), SUM ( fact_player_games[fga] ) )", "0.0%", "Player"),
    ("fact_player_games", "Player 3P %",
     "DIVIDE ( SUM ( fact_player_games[fg3m] ), SUM ( fact_player_games[fg3a] ) )", "0.0%", "Player"),
    # ---- season comparison (two disconnected season tables + a stat list)
    ("fact_player_games", "Stat Value",
     "IF ( [Player Games] > 0, SWITCH ( SELECTEDVALUE ( compare_stat[Stat] ),"
     ' "Games", [Player Games], "Minutes", [Minutes per Game], "Points", [PPG], "Rebounds", [RPG],'
     ' "Assists", [APG], "3-pointers made", [3PM per Game], "Steals", [Steals per Game],'
     ' "Blocks", [Blocks per Game], "FG %", [Player FG %], "3P %", [Player 3P %], "TS %", [TS %],'
     ' "Double-doubles", [Double-Doubles] ) )', None, "Season Comparison"),
    ("fact_player_games", "Value A",
     "CALCULATE ( [Stat Value], TREATAS ( VALUES ( compare_season_a[Season] ), dim_season[season] ) )",
     None, "Season Comparison"),
    ("fact_player_games", "Value B",
     "CALCULATE ( [Stat Value], TREATAS ( VALUES ( compare_season_b[Season] ), dim_season[season] ) )",
     None, "Season Comparison"),
    ("fact_player_games", "Season A Text",
     'VAR v = [Value A] RETURN IF ( ISBLANK ( v ), "–", FORMAT ( v, SELECTEDVALUE ( compare_stat[Format], "0.0" ) ) )',
     None, "Season Comparison"),
    ("fact_player_games", "Season B Text",
     'VAR v = [Value B] RETURN IF ( ISBLANK ( v ), "–", FORMAT ( v, SELECTEDVALUE ( compare_stat[Format], "0.0" ) ) )',
     None, "Season Comparison"),
    ("fact_player_games", "Change",
     "IF ( NOT ISBLANK ( [Value A] ) && NOT ISBLANK ( [Value B] ), [Value B] - [Value A] )", None,
     "Season Comparison"),
    ("fact_player_games", "Change Text",
     'VAR c = [Change] VAR f = SELECTEDVALUE ( compare_stat[Format], "0.0" ) RETURN '
     'IF ( ISBLANK ( c ), "–", IF ( c > 0, "+" ) & IF ( f = "0.0%", FORMAT ( c * 100, "0.0" ) & " pts",'
     ' FORMAT ( c, f ) ) )', None, "Season Comparison"),
    ("fact_player_games", "Change %",
     'IF ( SELECTEDVALUE ( compare_stat[Format] ) <> "0.0%", DIVIDE ( [Change], [Value A] ) )',
     '+0.0%;-0.0%;0.0%', "Season Comparison"),
    ("fact_player_games", "Change Color",
     'VAR c = ROUND ( [Change], 3 ) RETURN SWITCH ( TRUE (), SELECTEDVALUE ( compare_stat[Stat] ) = "Games"'
     ' || ISBLANK ( c ) || ABS ( c ) < 0.05 && SELECTEDVALUE ( compare_stat[Format] ) <> "0.0%"'
     ' || ABS ( c ) < 0.0005, "#8A94A3", c > 0, "#1E8E5A", "#C9302C" )',
     None, "Formatting"),
    ("fact_player_games", "Chart Season A", "IF ( SELECTEDVALUE ( compare_stat[In Chart] ) = 1, [Value A] )",
     "0.0", "Season Comparison"),
    ("fact_player_games", "Chart Season B", "IF ( SELECTEDVALUE ( compare_stat[In Chart] ) = 1, [Value B] )",
     "0.0", "Season Comparison"),
    ("fact_player_games", "Compare Games",
     'CALCULATE ( [Season A Text] & "  →  " & [Season B Text], compare_stat[Stat] = "Games" )', None,
     "Season Comparison"),
    ("fact_player_games", "Compare Points",
     'CALCULATE ( [Season A Text] & "  →  " & [Season B Text], compare_stat[Stat] = "Points" )', None,
     "Season Comparison"),
    ("fact_player_games", "Compare Rebounds",
     'CALCULATE ( [Season A Text] & "  →  " & [Season B Text], compare_stat[Stat] = "Rebounds" )', None,
     "Season Comparison"),
    ("fact_player_games", "Compare Assists",
     'CALCULATE ( [Season A Text] & "  →  " & [Season B Text], compare_stat[Stat] = "Assists" )', None,
     "Season Comparison"),
    ("fact_player_games", "Compare TS %",
     'CALCULATE ( [Season A Text] & "  →  " & [Season B Text], compare_stat[Stat] = "TS %" )', None,
     "Season Comparison"),
    ("fact_player_games", "PPG (min 15 games)", "IF ( [Player Games] >= 15, [PPG] )", "0.0", "Player"),
    ("fact_player_games", "TS % (min 15 games)", "IF ( [Player Games] >= 15, [TS %] )", "0.0%", "Player"),
    # ---- model predictions
    ("fact_predictions", "Graded Games",
     'CALCULATE ( COUNTROWS ( fact_predictions ), fact_predictions[status] = "Graded" )', "#,0", "Model"),
    ("fact_predictions", "Model Accuracy",
     'DIVIDE ( CALCULATE ( SUM ( fact_predictions[winner_correct] ), fact_predictions[status] = "Graded" ),'
     " [Graded Games] )", "0.0%", "Model"),
    ("fact_predictions", "Avg Confidence",
     'CALCULATE ( AVERAGE ( fact_predictions[confidence] ), fact_predictions[status] = "Graded" )',
     "0.0%", "Model"),
    ("fact_predictions", "Calibration Gap", "[Model Accuracy] - [Avg Confidence]", "+0.0%;-0.0%;0.0%",
     "Model"),
    ("fact_predictions", "Brier Score",
     'CALCULATE ( AVERAGE ( fact_predictions[brier] ), fact_predictions[status] = "Graded" )', "0.000",
     "Model"),
    ("fact_predictions", "Model Spread MAE", "AVERAGE ( fact_predictions[spread_abs_error] )", "0.0", "Model"),
    ("fact_predictions", "Market Spread MAE",
     "AVERAGE ( fact_predictions[market_spread_abs_error] )", "0.0", "Model"),
    ("fact_predictions", "Cumulative Accuracy",
     "VAR d = MAX ( dim_date[Date] ) "
     "VAR lastGraded = CALCULATE ( MAX ( fact_predictions[game_date] ), REMOVEFILTERS ( dim_date ),"
     " fact_predictions[status] = \"Graded\" ) "
     "RETURN IF ( d <= lastGraded, CALCULATE ( [Model Accuracy], REMOVEFILTERS ( dim_date ),"
     " fact_predictions[game_date] <= d ) )", "0.0%", "Model"),
    # ---- formatting helpers (used for conditional font colors)
    ("fact_predictions", "Result Color",
     'SWITCH ( SELECTEDVALUE ( fact_predictions[result] ), "Correct", "#1E8E5A", "Wrong", "#C9302C", "#8A94A3" )',
     None, "Formatting"),
    ("data_quality_checks", "Status Color",
     'IF ( SELECTEDVALUE ( data_quality_checks[status] ) = "Pass", "#1E8E5A", "#D9822B" )', None, "Formatting"),
    # ---- data quality
    ("data_quality_checks", "Checks Run", "COUNTROWS ( data_quality_checks )", "0", "Data Quality"),
    ("data_quality_checks", "Checks Passed",
     'CALCULATE ( COUNTROWS ( data_quality_checks ), data_quality_checks[status] = "Pass" ) + 0', "0",
     "Data Quality"),
    ("data_quality_checks", "Check Pass Rate", "DIVIDE ( [Checks Passed], [Checks Run] )", "0%",
     "Data Quality"),
    ("data_quality_checks", "Records Checked", "SUM ( data_quality_checks[records_checked] )", "#,0",
     "Data Quality"),
    ("data_quality_checks", "Issues Found", "SUM ( data_quality_checks[issues] )", "#,0", "Data Quality"),
]

RELATIONSHIPS = [
    ("fact_team_games", "team", "dim_team", "team"),
    ("fact_team_games", "season", "dim_season", "season"),
    ("fact_team_games", "game_date", "dim_date", "Date"),
    ("fact_player_games", "team", "dim_team", "team"),
    ("fact_player_games", "season", "dim_season", "season"),
    ("fact_player_games", "game_date", "dim_date", "Date"),
    ("fact_player_games", "player_id", "dim_player", "player_id"),
    ("fact_predictions", "season", "dim_season", "season"),
    ("fact_predictions", "game_date", "dim_date", "Date"),
]

DATE_DAX = """
VAR Base = CALENDAR ( DATE ( 2021, 10, 1 ), DATE ( 2027, 7, 31 ) )
RETURN
    ADDCOLUMNS (
        Base,
        "Year", YEAR ( [Date] ),
        "Month Start", DATE ( YEAR ( [Date] ), MONTH ( [Date] ), 1 ),
        "Month", FORMAT ( [Date], "mmm yyyy" ),
        "Season Month", FORMAT ( [Date], "mmm" ),
        "Season Month Order", IF ( MONTH ( [Date] ) >= 8, MONTH ( [Date] ) - 7, MONTH ( [Date] ) + 5 )
    )
"""
DATE_COLS = [("Date", "dateTime", "dd mmm yyyy"), ("Year", "int64", "0"),
             ("Month Start", "dateTime", "mmm yyyy"), ("Month", "string", None),
             ("Season Month", "string", None), ("Season Month Order", "int64", "0")]


STATS = [("Games", "0", 0), ("Minutes", "0.0", 0), ("Points", "0.0", 1), ("Rebounds", "0.0", 1),
         ("Assists", "0.0", 1), ("3-pointers made", "0.0", 1), ("Steals", "0.0", 1), ("Blocks", "0.0", 1),
         ("FG %", "0.0%", 0), ("3P %", "0.0%", 0), ("TS %", "0.0%", 0), ("Double-doubles", "0", 0)]
CALC_TABLES = {
    "compare_season_a": ('SELECTCOLUMNS ( dim_season, "Season", dim_season[season] )',
                         [("Season", "string", None, None, False)]),
    "compare_season_b": ('SELECTCOLUMNS ( dim_season, "Season", dim_season[season] )',
                         [("Season", "string", None, None, False)]),
    "compare_stat": ('DATATABLE ( "Stat", STRING, "Order", INTEGER, "Format", STRING, "In Chart", INTEGER, {\n'
                     + ",\n".join(f'    {{ "{n}", {i + 1}, "{f}", {c} }}' for i, (n, f, c) in enumerate(STATS))
                     + "\n} )",
                     [("Stat", "string", None, "Order", False), ("Order", "int64", "0", None, True),
                      ("Format", "string", None, None, True), ("In Chart", "int64", "0", None, True)]),
}


def build_calc_table(name):
    dax, cols = CALC_TABLES[name]
    out = [f"table {name}", f"\tlineageTag: {tag(name)}", ""]
    for c, dtype, fmt, sort_by, hidden in cols:
        out.append(tmdl_column(name, c, dtype, fmt, source=f"[{c}]", hidden=hidden, sort_by=sort_by))
    body = "\n".join("\t\t\t\t" + line for line in dax.splitlines())
    out.append(f"\tpartition {name} = calculated\n\t\tmode: import\n\t\tsource = ```\n{body}\n\t\t\t\t```\n")
    out.append("\tannotation PBI_Id = " + tag(name, "id").replace("-", "") + "\n")
    return "\n".join(out)


def col_types(table):
    df = pd.read_csv(DATA / f"{table}.csv", nrows=5000)
    out = []
    for c in df.columns:
        if c.endswith("_date"):
            out.append((c, "dateTime", "type date"))
        elif pd.api.types.is_integer_dtype(df[c]) and not c.endswith(("_spread", "_total")):
            out.append((c, "int64", "Int64.Type"))
        elif pd.api.types.is_numeric_dtype(df[c]):
            out.append((c, "double", "type number"))
        else:
            out.append((c, "string", "type text"))
    return out


def tmdl_measure(name, dax, fmt, folder, table):
    lines = [f"\tmeasure {q(name)} = {dax}"]
    if fmt:
        lines.append(f'\t\tformatString: {fmt}')
    lines.append(f"\t\tdisplayFolder: {folder}")
    lines.append(f"\t\tlineageTag: {tag(table, 'measure', name)}")
    return "\n".join(lines) + "\n"


def tmdl_column(table, name, dtype, fmt=None, source=None, hidden=False, sort_by=None, key=False):
    lines = [f"\tcolumn {q(name)}", f"\t\tdataType: {dtype}"]
    if key:
        lines.append("\t\tisKey")
    if hidden:
        lines.append("\t\tisHidden")
    if fmt:
        lines.append(f"\t\tformatString: {fmt}")
    lines += [f"\t\tlineageTag: {tag(table, 'column', name)}", "\t\tsummarizeBy: none",
              f"\t\tsourceColumn: {source or name}"]
    if sort_by:
        lines.append(f"\t\tsortByColumn: {q(sort_by)}")
    lines += ["", "\t\tannotation SummarizationSetBy = Automatic"]
    return "\n".join(lines) + "\n"


def build_table(table):
    cols = col_types(table)
    types = ", ".join(f'{{"{c}", {m}}}' for c, _, m in cols)
    m = [
        "let",
        "    Source = GoogleBigQuery.Database([BillingProject = BigQueryProject]),",
        "    Project = Source{[Name = BigQueryProject]}[Data],",
        '    Dataset = Project{[Name = "nba_analytics", Kind = "Schema"]}[Data],',
        f'    View = Dataset{{[Name = "pbi_{table}", Kind = "View"]}}[Data],',
        f'    Typed = Table.TransformColumnTypes(View, {{{types}}})',
        "in",
        "    Typed",
    ]
    out = [f"table {q(table)}", f"\tlineageTag: {tag(table)}", ""]
    for t, name, dax, fmt, folder in MEASURES:
        if t == table:
            out.append(tmdl_measure(name, dax, fmt, folder, table))
    for c, dtype, _ in cols:
        fmt = FORMATS.get(dtype) if c not in ("check_order", "season_start_year", "games_in_data") else "0"
        fmt = COLUMN_FORMATS.get((table, c), fmt)
        out.append(tmdl_column(table, c, dtype, fmt if dtype != "string" else None,
                               hidden=c in HIDDEN.get(table, set())))
    out.append(f"\tpartition {q(table)} = m\n\t\tmode: import\n\t\tsource =\n"
               + "\n".join("\t\t\t\t" + line for line in m) + "\n")
    out.append("\tannotation PBI_ResultType = Table\n")
    return "\n".join(out)


def build_date_table():
    out = ["table dim_date", f"\tlineageTag: {tag('dim_date')}", "\tdataCategory: Time", ""]
    for name, dtype, fmt in DATE_COLS:
        out.append(tmdl_column("dim_date", name, dtype, fmt, source=f"[{name}]", key=name == "Date",
                               sort_by="Season Month Order" if name == "Season Month" else
                               ("Month Start" if name == "Month" else None)))
    dax = "\n".join("\t\t\t\t" + line for line in DATE_DAX.strip().splitlines())
    out.append(f"\tpartition dim_date = calculated\n\t\tmode: import\n\t\tsource = ```\n{dax}\n\t\t\t\t```\n")
    out.append("\tannotation PBI_Id = " + tag("dim_date", "id").replace("-", "") + "\n")
    return "\n".join(out)


def build_semantic_model():
    if SM.exists():
        shutil.rmtree(SM / "definition", ignore_errors=True)
    write_json(SM / ".platform", {
        "$schema": f"{SCHEMA}/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": tag("semantic-model")}})
    write_json(SM / "definition.pbism", {
        "$schema": f"{SCHEMA}/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.2", "settings": {}})
    d = SM / "definition"
    write(d / "database.tmdl", "database\n\tcompatibilityLevel: 1600\n")
    order = ["BigQueryProject"] + TABLES
    write(d / "model.tmdl",
          "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n"
          "\tdiscourageImplicitMeasures\n\tsourceQueryCulture: en-US\n\tdataAccessOptions\n"
          "\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n"
          f"annotation PBI_QueryOrder = {json.dumps(order)}\n\n"
          "annotation __PBI_TimeIntelligenceEnabled = 0\n\n"
          + "".join(f"ref table {q(t)}\n" for t in TABLES + ["dim_date"] + list(CALC_TABLES)))
    write(d / "expressions.tmdl",
          'expression BigQueryProject = "nba-analytics-503718" meta [IsParameterQuery = true, Type = "Text",'
          ' IsParameterQueryRequired = true]\n'
          f"\tlineageTag: {tag('BigQueryProject')}\n\n\tannotation PBI_ResultType = Text\n")
    for t in TABLES:
        write(d / "tables" / f"{t}.tmdl", build_table(t))
    write(d / "tables" / "dim_date.tmdl", build_date_table())
    for t in CALC_TABLES:
        write(d / "tables" / f"{t}.tmdl", build_calc_table(t))
    rel = []
    for ft, fc, tt, tc in RELATIONSHIPS:
        rel.append(f"relationship {tag('rel', ft, fc)}\n\tfromColumn: {q(ft)}.{q(fc)}\n"
                   f"\ttoColumn: {q(tt)}.{q(tc)}\n")
    write(d / "relationships.tmdl", "\n".join(rel))


# --------------------------------------------------------------------------------------
# Report (PBIR)
# --------------------------------------------------------------------------------------
def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


NAVY, BLUE, LIGHT, INK, MUTED = "#17324D", "#2F6CA3", "#DCE7F3", "#1B2430", "#6B7686"


def color(hex_):
    return {"solid": {"color": {"expr": {"Literal": {"Value": f"'{hex_}'"}}}}}


def data_bars(query_ref, positive="#C3D8EE"):
    return {"properties": {"dataBars": {"positiveColor": color(positive), "negativeColor": color("#E8A3A0"),
                                        "axisColor": color("#9AA5B4"), "reverseDirection": lit("false"),
                                        "hideText": lit("false")}},
            "selector": {"metadata": query_ref}}


def gradient(query_ref, entity, measure, low="#F6C9C6", mid="#FFFFFF", high="#BFE3CF"):
    rule = {"FillRule": {
        "Input": {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": measure}},
        "FillRule": {"linearGradient3": {
            "min": {"color": {"Literal": {"Value": f"'{low}'"}}},
            "mid": {"color": {"Literal": {"Value": f"'{mid}'"}}, "value": {"Literal": {"Value": "0D"}}},
            "max": {"color": {"Literal": {"Value": f"'{high}'"}}},
            "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}}}}}}
    return {"properties": {"backColor": {"solid": {"color": {"expr": rule}}}},
            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}], "metadata": query_ref}}


def font_by_measure(query_ref, entity, measure):
    expr = {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": measure}}
    return {"properties": {"fontColor": {"solid": {"color": {"expr": expr}}}},
            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}], "metadata": query_ref}}


def table_objects(column_formatting=None, values=None):
    obj = {"total": [{"properties": {"totals": lit("false")}}]}
    if column_formatting:
        obj["columnFormatting"] = column_formatting
    if values:
        obj["values"] = values
    return obj


NO_FRAME = {"background": [{"properties": {"show": lit("false")}}],
            "border": [{"properties": {"show": lit("false")}}],
            "dropShadow": [{"properties": {"show": lit("false")}}]}


def field(entity, prop, measure=False):
    kind = "Measure" if measure else "Column"
    return {kind: {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


MEASURE_TABLE = {name: t for t, name, *_ in MEASURES}


def F(ref):
    """'Table.Column' for a column, '[Measure]' for a measure."""
    if ref.startswith("["):
        name = ref[1:-1]
        return field(MEASURE_TABLE[name], name, True), f"{MEASURE_TABLE[name]}.{name}", name
    t, c = ref.split(".", 1)
    return field(t, c), ref, c


class Page:
    def __init__(self, name, title):
        self.name, self.title, self.visuals = name, title, []

    def add(self, vtype, x, y, w, h, roles=None, title=None, sort=None, objects=None, extra=None,
            filters=None, title_color=None):
        n = f"{self.name}_v{len(self.visuals) + 1:02d}"
        visual = {"visualType": vtype}
        if roles:
            qs = {}
            for role, refs in roles.items():
                projs = []
                for r in refs:
                    r, _, display = r.partition("|")
                    f, qref, native = F(r)
                    proj = {"field": f, "queryRef": qref, "nativeQueryRef": native}
                    if display:
                        proj["displayName"] = display
                    projs.append(proj)
                qs[role] = {"projections": projs}
            visual["query"] = {"queryState": qs}
            if sort:
                ref, direction = sort
                visual["query"]["sortDefinition"] = {
                    "sort": [{"field": F(ref)[0], "direction": direction}], "isDefaultSort": False}
        if vtype == "tableEx":
            objects = dict(objects or {})
            objects["columnWidth"] = self._widths(roles["Values"], w)
        if objects:
            visual["objects"] = objects
        vco = {}
        if title:
            vco["title"] = [{"properties": {"show": lit("true"), "text": lit(f"'{title}'")}}]
            if title_color:
                vco["title"][0]["properties"].update({"fontColor": color(title_color)})
        if extra:
            vco.update(extra)
        if vco:
            visual["visualContainerObjects"] = vco
        visual["drillFilterOtherVisuals"] = True
        container = {
            "$schema": f"{SCHEMA}/item/report/definition/visualContainer/2.9.0/schema.json",
            "name": n,
            "position": {"x": x, "y": y, "z": len(self.visuals) * 1000, "width": w, "height": h,
                         "tabOrder": len(self.visuals) * 1000},
            "visual": visual}
        if filters:
            container["filterConfig"] = {"filters": filters}
        self.visuals.append(container)

    @staticmethod
    def _widths(refs, visual_width):
        """Spread the table's columns over the full visual width (names wider than numbers)."""
        wide = ("team_name", "player_name", "check_name")
        weights = []
        for r in refs:
            ref = r.split("|")[0]
            special = {"data_quality_checks.check_order": 0.35, "[Record]": 1.3, "[Player Games]": 1.25,
                       "compare_stat.Stat": 2.0}
            weights.append(special.get(ref, 3.2 if ref.endswith(wide) else 1.0 if ref.startswith("[") else 1.3))
        usable = visual_width - 48
        out = []
        for r, wt in zip(refs, weights):
            qref = F(r.split("|")[0])[1]
            out.append({"properties": {"value": lit(f"{usable * wt / sum(weights):.1f}D")},
                        "selector": {"metadata": qref}})
        return out

    def header(self, title, subtitle):
        """Navy band across the top of the page with the page title."""
        self.add("textbox", 0, 0, 1280, 76, objects={"general": [{"properties": {"paragraphs": [
            {"textRuns": [{"value": title, "textStyle": {"fontFamily": "Segoe UI Semibold", "fontSize": "20pt",
                                                           "color": "#FFFFFF"}}]},
            {"textRuns": [{"value": subtitle, "textStyle": {"fontFamily": "Segoe UI", "fontSize": "10pt",
                                                              "color": "#AFC3DA"}}]}]}}]},
                 extra={"background": [{"properties": {"show": lit("true"), "color": color(NAVY),
                                                       "transparency": lit("0D")}}],
                        "border": [{"properties": {"show": lit("false")}}],
                        "dropShadow": [{"properties": {"show": lit("false")}}],
                        "padding": [{"properties": {"top": lit("10D"), "left": lit("22D")}}]})

    def text(self, x, y, w, h, value, size="11pt", color=INK):
        self.add("textbox", x, y, w, h, objects={"general": [{"properties": {"paragraphs": [
            {"textRuns": [{"value": value, "textStyle": {"fontFamily": "Segoe UI", "fontSize": size,
                                                           "color": color}}]}]}}]}, extra=dict(NO_FRAME))

    def slicer(self, x, y, w, h, ref, title, default=None, search=False):
        entity, prop = ref.split(".", 1)
        objects = {"data": [{"properties": {"mode": lit("'Dropdown'")}}],
                   "header": [{"properties": {"show": lit("false")}}],
                   "items": [{"properties": {"fontColor": color("#FFFFFF"), "background": color("#24486B"),
                                             "outlineColor": color("#5F7A99"), "textSize": lit("10D")}}]}
        if default is not None:
            objects["selection"] = [{"properties": {"singleSelect": lit("true")}}]
            objects["general"] = [{"properties": {"filter": {"filter": {
                "Version": 2, "From": [{"Name": "s", "Entity": entity, "Type": 0}],
                "Where": [{"Condition": {"In": {
                    "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "s"}}, "Property": prop}}],
                    "Values": [[{"Literal": {"Value": f"'{default}'"}}]]}}}]}}}}]
        if search:
            objects.setdefault("general", [{"properties": {}}])[0]["properties"]["selfFilterEnabled"] = lit("true")
        self.add("slicer", x, y, w, h, {"Values": [ref]}, title=title, objects=objects,
                 title_color="#FFFFFF", extra=dict(NO_FRAME))

    def card(self, x, y, measure, title, w=200, h=110, size=26):
        self.add("card", x, y, w, h, {"Values": [measure]}, title=title, title_color=MUTED,
                 objects={"labels": [{"properties": {"fontSize": lit(f"{size}D"), "labelDisplayUnits": lit("1D"),
                                                     "color": color(NAVY), "fontFamily": lit("'Segoe UI Semibold'")}}],
                          "categoryLabels": [{"properties": {"show": lit("false")}}]})


def report_pages():
    pages = []
    W = 1280
    # 1 League overview -------------------------------------------------------------------
    p = Page("league", "League Overview")
    p.header("NBA League Overview", "Five and a half seasons of games, 2021-22 to 2026-27")
    p.slicer(1040, 6, 216, 64, "fact_team_games.game_phase", "Game phase", "Regular Season")
    for i, (m, t) in enumerate([("[Games]", "Games"), ("[Points per Game]", "Points per game"),
                                ("[Pace]", "Pace (poss. per 48 min)"), ("[3PA Rate]", "3-point attempt rate"),
                                ("[Home Win %]", "Home win %")]):
        p.card(24 + i * 248, 84, m, t, w=232)
    p.add("lineChart", 24, 210, 404, 240, {"Category": ["dim_season.season"], "Y": ["[Pace]"]},
          title="Pace by season")
    p.add("lineChart", 438, 210, 404, 240, {"Category": ["dim_season.season"], "Y": ["[3PA Rate]"]},
          title="3-point attempt rate by season")
    p.add("clusteredColumnChart", 852, 210, 404, 240,
          {"Category": ["dim_season.season"], "Y": ["[Home Win %]"]}, title="Home win % by season")
    p.add("lineChart", 24, 460, 1232, 240,
          {"Category": ["dim_date.Season Month"], "Y": ["[Points per Game]"], "Series": ["dim_season.season"]},
          title="Points per game by month of the season")
    pages.append(p)
    # 2 Team standings --------------------------------------------------------------------
    p = Page("standings", "Team Standings")
    p.header("Team Standings", "Record and efficiency per 100 possessions")
    p.slicer(592, 6, 210, 64, "dim_season.season", "Season", "2026-27")
    p.slicer(818, 6, 210, 64, "fact_team_games.game_phase", "Game phase", "Regular Season")
    p.slicer(1044, 6, 212, 64, "dim_team.conference", "Conference")
    p.add("tableEx", 24, 84, 620, 616,
          {"Values": ["dim_team.team_name|Team", "dim_team.conference|Conf", "[Record]", "[Win %]",
                      "[Net Rating]|Net", "[Offensive Rating]|ORtg", "[Defensive Rating]|DRtg", "[Pace]"]},
          title="Standings", sort=("[Win %]", "Descending"),
          objects=table_objects([data_bars("fact_team_games.Win %")],
                                [gradient("fact_team_games.Net Rating", "fact_team_games", "Net Rating")]))
    p.add("scatterChart", 656, 84, 600, 340,
          {"Category": ["dim_team.team"], "X": ["[Offensive Rating]"], "Y": ["[Defensive Rating]"]},
          title="Offense vs defense (points per 100 possessions; lower defense is better)",
          objects={"categoryLabels": [{"properties": {"show": lit("true")}}]})
    p.add("clusteredBarChart", 656, 434, 600, 266,
          {"Category": ["dim_team.team"], "Y": ["[Net Rating]"]}, title="Net rating by team",
          sort=("[Net Rating]", "Descending"))
    pages.append(p)
    # 3 Team detail -----------------------------------------------------------------------
    p = Page("team", "Team Detail")
    p.header("Team Detail", "One team, one season")
    p.slicer(430, 6, 200, 64, "dim_season.season", "Season", "2026-27")
    p.slicer(646, 6, 230, 64, "fact_team_games.game_phase", "Game phase", "Regular Season")
    p.slicer(892, 6, 364, 64, "dim_team.team_name", "Team", "Oklahoma City Thunder")
    for i, (m, t) in enumerate([("[Record]", "Record"), ("[Win %]", "Win %"), ("[Net Rating]", "Net rating"),
                                ("[Pace vs League]", "Pace vs league"), ("[Avg Margin]", "Avg margin")]):
        p.card(24 + i * 248, 84, m, t, w=232)
    p.add("clusteredColumnChart", 24, 210, 400, 240,
          {"Category": ["fact_team_games.home_away"], "Y": ["[Win %]"]}, title="Win % home vs away")
    p.add("lineChart", 434, 210, 822, 240, {"Category": ["dim_date.Month Start"], "Y": ["[Avg Margin]"]},
          title="Average margin by month")
    p.add("tableEx", 24, 460, 1232, 240,
          {"Values": ["dim_player.player_name|Player", "[Player Games]|Games", "[Minutes per Game]|MPG", "[PPG]",
                      "[RPG]", "[APG]", "[TS %]", "[Double-Doubles]"]},
          title="Player stats for the team", sort=("[PPG]", "Descending"),
          objects=table_objects([data_bars("fact_player_games.PPG")]))
    pages.append(p)
    # 4 Player stats ----------------------------------------------------------------------
    p = Page("players", "Player Stats")
    p.header("Player Statistics", "Per-game averages")
    p.slicer(608, 6, 200, 64, "dim_season.season", "Season", "2026-27")
    p.slicer(824, 6, 216, 64, "dim_team.team_name", "Team")
    p.slicer(1056, 6, 200, 64, "fact_player_games.game_phase", "Game phase")
    p.add("tableEx", 24, 84, 720, 616,
          {"Values": ["dim_player.player_name|Player", "dim_player.latest_team|Team", "[Player Games]|Games",
                      "[Minutes per Game]|MPG", "[PPG]", "[RPG]", "[APG]", "[3PM per Game]|3PM", "[TS %]",
                      "[Double-Doubles]|DD"]},
          title="Player leaderboard (10+ games)", sort=("[PPG]", "Descending"),
          objects=table_objects([data_bars("fact_player_games.PPG")]),
          filters=[{
              "name": "min_games", "type": "Advanced",
              "field": field("fact_player_games", "Player Games", True),
              "filter": {"Version": 2, "From": [{"Name": "f", "Entity": "fact_player_games", "Type": 0}],
                         "Where": [{"Condition": {"Comparison": {
                             "ComparisonKind": 2,
                             "Left": {"Measure": {"Expression": {"SourceRef": {"Source": "f"}},
                                                  "Property": "Player Games"}},
                             "Right": {"Literal": {"Value": "10L"}}}}}]}}])
    p.add("scatterChart", 756, 84, 500, 616,
          {"Category": ["dim_player.player_name"], "X": ["[PPG (min 15 games)]"], "Y": ["[TS % (min 15 games)]"]},
          title="Scoring volume vs efficiency (15+ games)")
    pages.append(p)
    # 5 Season comparison -----------------------------------------------------------------
    p = Page("compare", "Season Comparison")
    p.header("Season Comparison", "One player, two seasons side by side")
    p.slicer(392, 6, 300, 64, "dim_player.player_name", "Player", "Shai Gilgeous-Alexander", search=True)
    p.slicer(708, 6, 170, 64, "compare_season_a.Season", "Season A", "2025-26")
    p.slicer(894, 6, 170, 64, "compare_season_b.Season", "Season B", "2026-27")
    p.slicer(1080, 6, 176, 64, "fact_player_games.game_phase", "Game phase", "Regular Season")
    for i, (k, t) in enumerate([("Games", "Games"), ("Points", "Points per game"), ("Rebounds", "Rebounds per game"),
                                ("Assists", "Assists per game"), ("TS %", "True shooting %")]):
        p.card(24 + i * 249, 84, f"[Compare {k}]", f"{t}  (A → B)", w=236, h=100, size=20)
    right = lambda ref: {"properties": {"alignment": lit("'Right'")}, "selector": {"metadata": ref}}
    p.add("tableEx", 24, 196, 600, 504,
          {"Values": ["compare_stat.Stat|Stat", "[Season A Text]|Season A", "[Season B Text]|Season B",
                      "[Change Text]|Change", "[Change %]|Change %"]},
          title="Season A vs Season B", sort=("compare_stat.Stat", "Ascending"),
          objects=table_objects(
              [right("fact_player_games.Season A Text"), right("fact_player_games.Season B Text"),
               right("fact_player_games.Change Text")],
              [font_by_measure("fact_player_games.Change Text", "fact_player_games", "Change Color"),
               font_by_measure("fact_player_games.Change %", "fact_player_games", "Change Color")]))
    p.add("clusteredColumnChart", 636, 196, 620, 246,
          {"Category": ["compare_stat.Stat"], "Y": ["[Chart Season A]|Season A", "[Chart Season B]|Season B"]},
          title="Per-game stats, Season A vs Season B", sort=("compare_stat.Stat", "Ascending"),
          objects={"labels": [{"properties": {"show": lit("true"), "fontSize": lit("8D")}}]})
    p.add("lineChart", 636, 454, 620, 246,
          {"Category": ["dim_season.season"], "Y": ["[PPG]|Points", "[RPG]|Rebounds", "[APG]|Assists"]},
          title="Career by season (per game)", sort=("dim_season.season", "Ascending"))
    pages.append(p)
    # 6 Model performance -----------------------------------------------------------------
    p = Page("model", "Model Performance")
    p.header("Prediction Model Performance", "Pre-game predictions for 2026-27, graded after each game")
    for i, (m, t) in enumerate([("[Graded Games]", "Graded games"), ("[Model Accuracy]", "Winner accuracy"),
                                ("[Avg Confidence]", "Avg confidence"), ("[Brier Score]", "Brier score"),
                                ("[Model Spread MAE]", "Spread MAE (points)")]):
        p.card(24 + i * 248, 84, m, t, w=232)
    p.add("lineChart", 24, 210, 610, 250, {"Category": ["dim_date.Date"], "Y": ["[Cumulative Accuracy]"]},
          title="Cumulative winner accuracy")
    p.add("clusteredColumnChart", 646, 210, 610, 250,
          {"Category": ["fact_predictions.confidence_band"], "Y": ["[Avg Confidence]", "[Model Accuracy]"]},
          title="Calibration: predicted confidence vs actual accuracy",
          sort=("fact_predictions.confidence_band", "Ascending"))
    p.add("tableEx", 24, 470, 1232, 230,
          {"Values": ["fact_predictions.game_date|Date", "fact_predictions.away_team|Away",
                      "fact_predictions.home_team|Home", "fact_predictions.predicted_winner|Predicted winner",
                      "fact_predictions.confidence|Confidence", "fact_predictions.result|Result",
                      "fact_predictions.pred_spread|Predicted margin", "fact_predictions.actual_spread|Actual margin",
                      "fact_predictions.spread_abs_error|Margin error"]},
          title="Prediction log", sort=("fact_predictions.game_date", "Descending"),
          objects=table_objects(values=[font_by_measure("fact_predictions.result", "fact_predictions",
                                                        "Result Color")]))
    pages.append(p)
    # 6 Data quality ----------------------------------------------------------------------
    p = Page("quality", "Data Quality")
    p.header("Data Quality", "Automated checks that run on every data export")
    for i, (m, t) in enumerate([("[Checks Run]", "Checks run"), ("[Checks Passed]", "Checks passed"),
                                ("[Check Pass Rate]", "Pass rate"), ("[Records Checked]", "Records checked"),
                                ("[Issues Found]", "Issues found")]):
        p.card(24 + i * 248, 84, m, t, w=232)
    p.add("tableEx", 24, 210, 1232, 390,
          {"Values": ["data_quality_checks.check_order|#", "data_quality_checks.check_name|Check",
                      "data_quality_checks.category|Category", "data_quality_checks.records_checked|Records checked",
                      "data_quality_checks.issues|Issues", "data_quality_checks.issue_pct|Issue %",
                      "data_quality_checks.status|Status"]},
          title="Automated checks (run on every export)", sort=("data_quality_checks.check_order", "Ascending"),
          objects=table_objects(values=[font_by_measure("data_quality_checks.status", "data_quality_checks",
                                                        "Status Color")]))
    p.text(24, 612, 1232, 90,
           "Source data labels playoff games as regular season; the export derives the game phase "
           "(first 1,230 games of a season = regular season). Team totals and pace are rebuilt from "
           "player box scores so every season uses one method. The one score mismatch and the missing "
           "plus/minus values come from the source and are kept visible here instead of being hidden.",
           size="10pt", color=MUTED)
    pages.append(p)
    return pages


def _c(hex_):
    return {"solid": {"color": hex_}}


_CHART = {"categoryAxis": [{"showAxisTitle": False, "labelColor": _c(MUTED), "fontSize": 9, "fontFamily": "Segoe UI"}],
          "valueAxis": [{"showAxisTitle": False, "labelColor": _c(MUTED), "fontSize": 9, "fontFamily": "Segoe UI",
                         "gridlineColor": _c("#EAEEF3"), "gridlineStyle": "solid"}],
          "legend": [{"labelColor": _c(MUTED), "fontSize": 9, "fontFamily": "Segoe UI", "position": "Top"}],
          "labels": [{"color": _c(INK), "fontSize": 9}]}

THEME = {
    "name": "NBA Analytics",
    "dataColors": [BLUE, "#E4572E", "#F2A541", NAVY, "#76B7B2", "#8A94A3", "#59A14F", "#B07AA1"],
    "background": "#FFFFFF", "foreground": INK, "tableAccent": NAVY,
    "good": "#1E8E5A", "neutral": "#D9822B", "bad": "#C9302C",
    "textClasses": {
        "title": {"fontFace": "Segoe UI Semibold", "fontSize": 12, "color": NAVY},
        "label": {"fontFace": "Segoe UI", "fontSize": 10, "color": INK},
        "callout": {"fontFace": "Segoe UI Semibold", "fontSize": 26, "color": NAVY},
        "header": {"fontFace": "Segoe UI Semibold", "fontSize": 12, "color": NAVY}},
    "visualStyles": {
        "page": {"*": {"background": [{"color": _c("#F2F5F9"), "transparency": 0}],
                       "outspace": [{"color": _c("#F2F5F9"), "transparency": 0}]}},
        "*": {"*": {
            "background": [{"show": True, "color": _c("#FFFFFF"), "transparency": 0}],
            "border": [{"show": True, "color": _c("#E1E7EF"), "radius": 8}],
            "dropShadow": [{"show": True, "color": _c("#17324D"), "position": "Outer", "preset": "Custom",
                            "shadowSpread": 0, "shadowBlur": 8, "angle": 90, "shadowDistance": 2,
                            "transparency": 90}],
            "padding": [{"top": 8, "bottom": 8, "left": 12, "right": 12}],
            "title": [{"show": True, "fontColor": _c(NAVY), "fontSize": 12, "fontFamily": "Segoe UI Semibold"}],
            "visualHeader": [{"show": True}]}},
        "lineChart": {"*": {**_CHART, "lineStyles": [{"strokeWidth": 3}]}},
        "clusteredColumnChart": {"*": _CHART},
        "clusteredBarChart": {"*": _CHART},
        "scatterChart": {"*": {
            "categoryAxis": [{"showAxisTitle": True, "titleColor": _c(MUTED), "labelColor": _c(MUTED),
                              "fontSize": 9, "titleFontSize": 10, "gridlineColor": _c("#EAEEF3")}],
            "valueAxis": [{"showAxisTitle": True, "titleColor": _c(MUTED), "labelColor": _c(MUTED),
                           "fontSize": 9, "titleFontSize": 10, "gridlineColor": _c("#EAEEF3")}],
            "categoryLabels": [{"color": _c(MUTED), "fontSize": 8}],
            "markers": [{"markerSize": 6}]}},
        "card": {"*": {"labels": [{"color": _c(NAVY), "fontSize": 26, "fontFamily": "Segoe UI Semibold"}],
                       "categoryLabels": [{"show": False}]}},
        "slicer": {"*": {"items": [{"fontColor": _c(INK), "fontFamily": "Segoe UI", "textSize": 10}],
                         "header": [{"show": False}]}},
        "tableEx": {"*": {
            "grid": [{"gridVertical": False, "gridHorizontal": True, "gridHorizontalColor": _c("#EDF1F6"),
                      "gridHorizontalWeight": 1, "rowPadding": 5, "outlineColor": _c("#FFFFFF"),
                      "outlineWeight": 0, "textSize": 10}],
            "columnHeaders": [{"fontColor": _c("#FFFFFF"), "backColor": _c(NAVY), "fontFamily": "Segoe UI Semibold",
                               "fontSize": 11, "wordWrap": True, "outline": "None"}],
            "values": [{"fontColorPrimary": _c(INK), "backColorPrimary": _c("#FFFFFF"),
                        "fontColorSecondary": _c(INK), "backColorSecondary": _c("#F6F8FB"),
                        "fontFamily": "Segoe UI", "fontSize": 11, "outline": "None"}],
            "total": [{"fontColor": _c(NAVY), "backColor": _c("#E6EDF5"), "fontFamily": "Segoe UI Semibold"}]}},
    },
}


def build_report():
    if RP.exists():
        shutil.rmtree(RP / "definition", ignore_errors=True)
    write_json(RP / ".platform", {
        "$schema": f"{SCHEMA}/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "Report", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": tag("report")}})
    write_json(RP / "definition.pbir", {
        "$schema": f"{SCHEMA}/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    d = RP / "definition"
    write_json(d / "version.json", {
        "$schema": f"{SCHEMA}/item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
    write_json(d / "report.json", {
        "$schema": f"{SCHEMA}/item/report/definition/report/3.3.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU10", "type": "SharedResources",
                          "reportVersionAtImport": {"visual": "1.8.95", "report": "2.0.95", "page": "1.3.95"}},
            "customTheme": {"name": "NBA_Analytics_Theme.json", "type": "RegisteredResources",
                            "reportVersionAtImport": {"visual": "1.8.95", "report": "2.0.95", "page": "1.3.95"}}},
        "resourcePackages": [
            {"name": "SharedResources", "type": "SharedResources",
             "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
            {"name": "RegisteredResources", "type": "RegisteredResources",
             "items": [{"name": "NBA_Analytics_Theme.json", "path": "NBA_Analytics_Theme.json",
                        "type": "CustomTheme"}]}]})
    res = RP / "StaticResources"
    theme = BASE_THEME
    (res / "SharedResources" / "BaseThemes").mkdir(parents=True, exist_ok=True)
    shutil.copy(theme, res / "SharedResources" / "BaseThemes" / "CY24SU10.json")
    write_json(res / "RegisteredResources" / "NBA_Analytics_Theme.json", THEME)
    pages = report_pages()
    write_json(d / "pages" / "pages.json", {
        "$schema": f"{SCHEMA}/item/report/definition/pagesMetadata/1.1.0/schema.json",
        "pageOrder": [p.name for p in pages], "activePageName": pages[0].name})
    for p in pages:
        write_json(d / "pages" / p.name / "page.json", {
            "$schema": f"{SCHEMA}/item/report/definition/page/2.1.0/schema.json",
            "name": p.name, "displayName": p.title, "displayOption": "FitToPage", "height": 720, "width": 1280})
        for v in p.visuals:
            write_json(d / "pages" / p.name / "visuals" / v["name"] / "visual.json", v)


def main():
    write_json(HERE / f"{NAME}.pbip", {
        "$schema": f"{SCHEMA}/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True}})
    build_semantic_model()
    build_report()
    print(f"Built {HERE / (NAME + '.pbip')}")


if __name__ == "__main__":
    main()
