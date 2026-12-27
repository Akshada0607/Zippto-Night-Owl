import os
import numpy as np
import pandas as pd

CLEAN_PATH = "data/processed/orders_clean.csv"
RAW_PATH = "data/raw/orders.csv"
LOG_PATH = "outputs/cleaning_log.csv"
EXP_PATH = "data/raw/experiment_assignment.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Load cleaned data ----
df = pd.read_csv(CLEAN_PATH, dtype=str, keep_default_na=False)
for c in ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["ts"] = pd.to_datetime(df["created_at_ist"])
df["hour"] = df.ts.dt.hour
df["band"] = np.where(df.hour < 4, "night", "day")  # night = 00:00 to 03:59 IST

orders = df[df.row_type == "order"]
delivered = orders[orders.status == "DELIVERED"]
since = delivered[delivered.period == "since_launch"]
refunds = df[df.row_type == "refund"]
refunds_since = refunds[refunds.parent_order_id.isin(set(since.order_id))].copy()
refunds_since["band"] = refunds_since.parent_order_id.map(
    since.drop_duplicates("order_id").set_index("order_id").band)

results = []


def add(q, question, query, answer):
    results.append(dict(q=q, question=question, query=query, answer=answer))


# Q1
add(1, "Delivered orders after cleaning (all 16 weeks)",
    "orders[orders.status == 'DELIVERED'] -> len()",
    len(delivered))

# Q2
g = since.groupby("city").gmv.sum().rename("gmv").to_frame()
g["refunds"] = refunds_since.groupby("city").gmv.sum()
g["net_gmv"] = g.gmv + g.refunds.fillna(0)
g = g.sort_values("net_gmv", ascending=False).round(2)
add(2, "Net GMV (GMV minus refunds) by city since launch, ranked",
    "since.groupby('city').gmv.sum() + refunds_since.groupby('city').gmv.sum(); sort desc",
    "; ".join(f"{c} {v:,.0f}" for c, v in g.net_gmv.items()))

# Q3
night_share = (since.band == "night").mean() * 100
add(3, "Share of orders since launch that are night orders (%)",
    "(since.band == 'night').mean() * 100",
    round(night_share, 2))

# Q4
aov = since.groupby("band").gmv.mean()
add(4, "Average order value (GMV) of night and day orders since launch",
    "since.groupby('band').gmv.mean()",
    f"night {aov['night']:.2f}; day {aov['day']:.2f}")

# Q5
since_t = since.assign(ontime=since.delivered_minutes <= since.promised_minutes)
ot = since_t.groupby("band").ontime.mean() * 100
add(5, "On-time % (delivered within promised minutes), night and day since launch",
    "(delivered_minutes <= promised_minutes).groupby(band).mean() * 100",
    f"night {ot['night']:.2f}%; day {ot['day']:.2f}%")

# Q6 and Q7: from margin_orders.py outputs (run margin_orders.py first)
summ = pd.read_csv(f"{OUT_DIR}/margin_summary_night_vs_day.csv").set_index("band")
add(6, "Contribution margin per order, night and day since launch (incl. store-nights with no orders)",
    "margin_orders.py -> margin_summary_night_vs_day.csv, margin_per_order_incl_zero_nights",
    f"night {summ.loc['night', 'margin_per_order_incl_zero_nights']:.2f}; "
    f"day {summ.loc['day', 'margin_per_order_incl_zero_nights']:.2f}")
ncity = pd.read_csv(f"{OUT_DIR}/night_margin_by_city.csv")
worst = ncity.sort_values("margin_per_night_order").iloc[0]
add(7, "City with the most negative contribution margin per night order",
    "margin_orders.py -> night_margin_by_city.csv, sorted ascending by margin_per_night_order",
    f"{worst.city} ({worst.margin_per_night_order:.2f} per night order)")

# Q8: reading A = 2+ night orders since launch; reading B = 2+ orders of any kind
night_orders_by_cust = since[since.band == "night"].groupby("customer_id").size()
rep_a = (night_orders_by_cust >= 2).mean() * 100
all_orders_by_cust = since.groupby("customer_id").size()
rep_b = (all_orders_by_cust.reindex(night_orders_by_cust.index) >= 2).mean() * 100
add(8, "Night repeat rate: % of customers with a night order since launch who placed 2 or more",
    "night_orders_by_cust = since[band=='night'].groupby('customer_id').size(); (>= 2).mean()*100",
    f"{rep_a:.2f}% (2+ night orders); {rep_b:.2f}% if counting all orders")

# Q9
ref_band = refunds_since.groupby("band").gmv.sum()
gmv_band = since.groupby("band").gmv.sum()
rr = (-ref_band / gmv_band) * 100
add(9, "Refund rate (refunded GMV as % of GMV), night and day since launch",
    "-refunds_since.groupby('band').gmv.sum() / since.groupby('band').gmv.sum() * 100",
    f"night {rr['night']:.2f}%; day {rr['day']:.2f}%")

# Q10: from cleaning log, step 3
log = pd.read_csv(LOG_PATH)
dups = int(log.loc[log.step == 3, "rows_affected"].iloc[0])
add(10, "How many duplicate order rows did you remove?",
    "cleaning_log.csv, step 3 rows_affected (after test removal)",
    dups)

# Q11: raw file
raw_created = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False, usecols=["created_at"])["created_at"]
utc_rows = int(raw_created.str.endswith("Z").sum())
add(11, "How many raw rows have timestamps in UTC?",
    "raw created_at.str.endswith('Z').sum()",
    utc_rows)

# Q12: experiment
ex = pd.read_csv(EXP_PATH, dtype=str)
night_per_user = since[since.band == "night"].groupby("customer_id").size()
ex["night_orders"] = ex.customer_id.map(night_per_user).fillna(0)
s = ex.groupby("experiment_group").night_orders.mean()
lift = (s["free_delivery"] - s["control"]) / s["control"] * 100
add(12, "Experiment: night orders per assigned user, free-delivery vs control, and % lift",
    "ex.groupby('experiment_group').night_orders.mean(); lift = (free - control) / control * 100",
    f"free {s['free_delivery']:.4f}; control {s['control']:.4f}; lift {lift:.2f}%")

# ---- Output ----
table = pd.DataFrame(results)
table.to_csv(f"{OUT_DIR}/answer_table.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(table[["q", "answer"]].to_string(index=False))
print("\nWritten: outputs/answer_table.csv")