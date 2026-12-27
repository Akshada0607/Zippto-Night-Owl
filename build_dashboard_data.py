import json
import os

import numpy as np
import pandas as pd

CLEAN_PATH = "data/processed/orders_clean.csv"
RAW_DIR = "data/raw"
OUT_DIR = "outputs"
LAUNCH = pd.Timestamp("2026-09-28")
os.makedirs(OUT_DIR, exist_ok=True)

with open(f"{RAW_DIR}/cost_sheet.json") as f:
    cost = json.load(f)
GM = cost["gross_margin_on_goods"]
PACK = cost["packaging_cost_per_order"]
NIGHT_STORE = cost["night_store_cost_per_store_per_night_inr"]
rider = pd.read_csv(f"{RAW_DIR}/cost_rider_by_hour.csv")
RIDER = dict(zip(rider.hour, rider.rider_cost_per_order))
stores = pd.read_csv(f"{RAW_DIR}/stores.csv", dtype=str)
NIGHT_IDS = stores.loc[stores.night_enabled == "True", "store_id"].tolist()
ex = pd.read_csv(f"{RAW_DIR}/experiment_assignment.csv", dtype=str)
GROUP = dict(zip(ex.customer_id, ex.experiment_group))

df = pd.read_csv(CLEAN_PATH, dtype=str, keep_default_na=False)
for c in ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["ts"] = pd.to_datetime(df.created_at_ist)
df["hour"] = df.ts.dt.hour
df["date"] = df.ts.dt.normalize()
df["band"] = np.where(df.hour < 4, "night", "day")
df["week"] = (df.date - LAUNCH).dt.days // 7 + 1

base = df[(df.row_type == "order") & (df.status == "DELIVERED") & (df.period == "since_launch")].copy()
base["net_revenue"] = GM * (base.gmv - base.discount) + base.delivery_fee
base["rider_cost"] = base.hour.map(RIDER)

# Night store cost, same method as margin_orders.py (calendar ends at last order date)
last_day = df[df.row_type == "order"].ts.max().normalize()
nights = pd.date_range(LAUNCH, last_day, freq="D")
cal = pd.MultiIndex.from_product([NIGHT_IDS, nights], names=["store_id", "date"]).to_frame(index=False)
cnt = base[base.band == "night"].groupby(["store_id", "date"]).size().rename("n").reset_index()
cal = cal.merge(cnt, how="left", on=["store_id", "date"]).fillna({"n": 0})
cal["per_order"] = np.where(cal.n > 0, NIGHT_STORE / np.maximum(cal.n, 1), 0.0)
base = base.merge(cal[["store_id", "date", "per_order"]], how="left", on=["store_id", "date"])
base["night_store_cost"] = np.where(base.band == "night", base.per_order.fillna(0), 0.0)
base["margin"] = base.net_revenue - base.rider_cost - PACK - base.night_store_cost
base["on_time"] = (base.delivered_minutes <= base.promised_minutes).astype(int)
base["experiment_group"] = base.customer_id.map(GROUP)

out = base[["order_id", "customer_id", "city", "date", "hour", "band", "week",
            "experiment_group", "gmv", "net_revenue", "margin", "on_time"]].copy()
out["date"] = out.date.dt.strftime("%Y-%m-%d")
out = out.round({"gmv": 2, "net_revenue": 2, "margin": 2})
out.to_csv(f"{OUT_DIR}/dashboard_orders.csv.gz", index=False, compression="gzip")

print("Rows:", len(out))
print("Night orders:", (out.band == "night").sum(), "| Night margin per order:", round(out[out.band == "night"].margin.mean(), 2))
print("Day margin per order:", round(out[out.band == "day"].margin.mean(), 2))
print("Experiment groups:", out.experiment_group.value_counts().to_dict())
print("Written: outputs/dashboard_orders.csv.gz")