import duckdb

con = duckdb.connect()

def load_flights(csv_path):

    return con.sql("""
    with labeled_flights as (
     
    SELECT 
    FlightDate,
    Distance,
    Reporting_Airline,
Flight_Number_Reporting_Airline,
CRSDepTime,
Dest,
    cast(substr(CRSDepTime,1,2) as integer)-1 as score_hour,
    case
    WHEN Cancelled = 1 OR Diverted = 1 THEN 1
    WHEN Cancelled = 0 AND Diverted = 0 AND ArrDel15 = 0 THEN 0
        WHEN Cancelled = 0 AND Diverted = 0 AND ArrDel15 = 1 THEN 1
    else null 
    end as is_disrupted
    FROM read_csv_auto(?)
        where Origin = 'JFK'
        and regexp_full_match(CRSDepTime, '(0[1-9]|1[0-9]|2[0-3])[0-5][0-9]')
        )
    select 
    FlightDate,
    score_hour,Distance,Dest,is_disrupted,
    COUNT(*) OVER (
    PARTITION BY FlightDate, score_hour
) AS scheduled_departures
    FROM labeled_flights
    ORDER BY FlightDate, Reporting_Airline,
         Flight_Number_Reporting_Airline, CRSDepTime, Dest

""",params=[csv_path]).df()

from pathlib import Path

data_dir = Path("D:/risk strategy")
file_prefix = "On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_"

features = ["score_hour", "Distance", "scheduled_departures"]
target = "is_disrupted"

january = load_flights(str(data_dir / f"{file_prefix}1.csv"))
february = load_flights(str(data_dir / f"{file_prefix}2.csv"))

assert january.columns.equals(february.columns), "两个月的字段不一致"

train = january.dropna(subset=features + [target])
valid = february.dropna(subset=features + [target])

print("1 月训练：", len(train), train["FlightDate"].min(), train["FlightDate"].max())
print("2 月测试：", len(valid), valid["FlightDate"].min(), valid["FlightDate"].max())


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

forest = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42,
)
forest.fit(train[features], train[target])
# print("随机森林参数：", forest.get_params())
# print("随机森林特征：", forest.feature_names_in_)

y_valid = valid[target]

forest_scores = forest.predict_proba(valid[features])[:, 1]
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

features_with_dest = features + ["Dest"]

preprocess = ColumnTransformer(
    transformers=[
        ("dest", OneHotEncoder(handle_unknown="ignore"), ["Dest"]),
    ],
    remainder="passthrough",
)

forest_with_dest = make_pipeline(preprocess, clone(forest))
forest_with_dest.fit(train[features_with_dest], train[target])

forest_dest_scores = forest_with_dest.predict_proba(
    valid[features_with_dest]
)[:, 1]

print(
    f"随机森林 + Dest AP:"
    f"{average_precision_score(valid[target], forest_dest_scores):.4f}"
)
print("训练 / 测试行数：", len(train), len(valid))
print(f"同分基线 AP:{y_valid.mean():.4f}")

print(f"随机森林 AP:{average_precision_score(y_valid, forest_scores):.4f}")



# # print("训练行数、异常率：", len(train), train[target].mean())
# # print("验证行数、异常率：", len(valid), valid[target].mean())
# # print(export_text(tree, feature_names=features))

# # valid_scores = tree.predict_proba(valid[features])[:, 1]
# # # print(pd.Series(valid_scores).value_counts().sort_index())
# # score_check = valid.assign(risk_score=valid_scores)

# # print(
# #     score_check.groupby("risk_score")["is_disrupted"]
# #     .agg(flight_count="size", actual_rate="mean")
# #     .sort_index(ascending=False)
# # )
# # from sklearn.metrics import average_precision_score

# # y_valid = valid["is_disrupted"]
# # print("决策树 AP:", average_precision_score(y_valid, valid_scores))
# # print("同分基线 AP:", y_valid.mean())

# daily = (
#     model_data.groupby("FlightDate")["is_disrupted"]
#     .agg(flight_count="size", disrupted_count="sum", disrupted_rate="mean")
#     .sort_index()
# )

# print(daily.to_string())

# con.sql("""
#     WITH hourly_flights AS (
#         SELECT
#             CAST(SUBSTR(CRSDepTime, 1, 2) AS INTEGER) - 1 AS score_hour,
#             ArrDel15
#         FROM read_csv_auto(
#             'D:/risk strategy/On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_1.csv'
#         )
#         WHERE Origin = 'JFK'
#           AND FlightDate = DATE '2025-01-20'
#           AND regexp_full_match(CRSDepTime, '(0[1-9]|1[0-9]|2[0-3])[0-5][0-9]')
#     )
#     SELECT
#         score_hour,
#         COUNT(*) FILTER (WHERE ArrDel15 IN (0, 1)) AS arrival_count,
#         COUNT(*) FILTER (WHERE ArrDel15 = 1) AS arrival_delay_count,
#         ROUND(
#             100.0 * COUNT(*) FILTER (WHERE ArrDel15 = 1)
#             / NULLIF(COUNT(*) FILTER (WHERE ArrDel15 IN (0, 1)), 0),
#             1
#         ) AS arrival_delay_pct
#     FROM hourly_flights
#     GROUP BY score_hour
#     ORDER BY score_hour
# """).show()

# 两个模型共用一次固定随机顺序，用来处理同分航班。
review = valid.assign(
    forest_score=forest_scores,
    forest_dest_score=forest_dest_scores
).sample(frac=1, random_state=42)

total_disrupted = int(review[target].sum())

daily_caught = {}
for name, score_col in [
    ("随机森林", "forest_score"),
    ("随机森林 + Dest", "forest_dest_score")
]:
    selected = (
        review.sort_values(score_col, ascending=False, kind="stable")
        .groupby(["FlightDate", "score_hour"], sort=False)
        .head(3)
    )
    caught = int(selected[target].sum())
    daily_caught[name] = selected.groupby("FlightDate")[target].sum()
    print(
        f"{name}：复核 {len(selected)} 班，"
        f"覆盖 {caught}/{total_disrupted} 班异常，"
        f"Recall@3 = {caught / total_disrupted:.1%}"
    )
import pandas as pd

daily = (
    pd.DataFrame(daily_caught)
    .reindex(sorted(review["FlightDate"].unique()))
    .fillna(0)
    .astype(int)
)

daily["净增命中"] = daily["随机森林 + Dest"] - daily["随机森林"]

print(daily.to_string())
print("全月合计：")
print(daily.sum().to_string())
batches = (
    review.groupby(["FlightDate", "score_hour"])[target]
    .agg(flight_count="size", disrupted_count="sum")
)

# 每批最多复核 3 班，不足 3 班就全选
batches["review_count"] = batches["flight_count"].clip(upper=3)

# 每班被随机选中的概率 = 复核名额 / 批次航班数
batches["expected_caught"] = (
    batches["review_count"] / batches["flight_count"]
    * batches["disrupted_count"]
)

expected_caught = batches["expected_caught"].sum()
expected_recall = expected_caught / total_disrupted

print(
    f"随机基线：复核 {batches['review_count'].sum()} 班，"
    f"预期覆盖 {expected_caught:.1f}/{total_disrupted} 班异常，"
    f"预期 Recall@3 = {expected_recall:.1%}"
)