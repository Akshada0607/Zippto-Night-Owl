import json
import os

import numpy as np
import pandas as pd

CLEAN_PATH = "data/processed/orders_clean.csv"
RAW_DIR = "data/raw"
OUT_DIR = "outputs"
LAUNCH = pd.Timestamp("2026-09-28")

os.makedirs(OUT_DIR, exist_ok=True)

# ---- Cost assumptions ----
with open(f"{RAW_DIR}/cost_sheet.json") as f:
    cost = json.load(f)
GM = cost["gross_margin_on_goods"]                              # 0.22
PACK = cost["packaging_cost_per_order"]                         # 7
NIGHT_STORE = cost["night_store_cost_per_store_per_night_inr"]  # 2300

rider = pd.read_csv(f"{RAW_DIR}/cost_rider_by_hour.csv")
RIDER_BY_HOUR = dict(zip(rider.hour, rider.rider_cost_per_order))

stores = pd.read_csv(f"{RAW_DIR}/stores.csv", dtype=str)
store_city = dict(zip(stores.store_id, stores.city))
night_store_ids = stores.loc[stores.night_enabled == "True", "store_id"].tolist()

# ---- Load cleaned orders ----
df = pd.read_csv(CLEAN_PATH, dtype=str, keep_default_na=False)
for c in ["gmv", "discount", "delivery_fee"]:
    df[c] = df[c].astype(float)
df["ts"] = pd.to_datetime(df["created_at_ist"])
df["hour"] = df.ts.dt.hour
df["date"] = df.ts.dt.normalize()
df["band"] = np.where(df.hour < 4, "night", "day")  # night = 00:00 to 03:59 IST

# ---- Base: delivered order rows since launch ----
base = df[(df.row_type == "order") & (df.status == "DELIVERED") & (df.period == "since_launch")].copy()
base["net_revenue"] = GM * (base.gmv - base.discount) + base.delivery_fee
base["rider_cost"] = base.hour.map(RIDER_BY_HOUR)
base["packaging"] = PACK

# ---- Store-night calendar: every night-enabled store x every night since launch ----
last_day = df[df.row_type == "order"].ts.max().normalize()
nights = pd.date_range(LAUNCH, last_day, freq="D")
calendar = pd.MultiIndex.from_product([night_store_ids, nights], names=["store_id", "date"]).to_frame(index=False)
calendar["city"] = calendar.store_id.map(store_city)

night_counts = (base[base.band == "night"]
                .groupby(["store_id", "date"]).size().rename("night_orders").reset_index())
calendar = calendar.merge(night_counts, on=["store_id", "date"], how="left")
calendar["night_orders"] = calendar.night_orders.fillna(0).astype(int)
calendar["cost_inr"] = NIGHT_STORE
calendar["cost_per_order"] = np.where(calendar.night_orders > 0,
                                      NIGHT_STORE / np.maximum(calendar.night_orders, 1), 0.0)

# ---- Allocate night store cost to the night orders of each store-night ----
base = base.merge(calendar[["store_id", "date", "cost_per_order"]], on=["store_id", "date"], how="left")
base["night_store_alloc"] = np.where(base.band == "night", base.cost_per_order.fillna(0.0), 0.0)

unallocated = calendar[calendar.night_orders == 0]  # store-nights with no orders
alloc_total = base.night_store_alloc.sum()
unalloc_total = unallocated.cost_inr.sum()
assert abs(alloc_total + unalloc_total - calendar.cost_inr.sum()) < 1, "night store cost does not reconcile"

base["margin"] = base.net_revenue - base.rider_cost - base.packaging - base.night_store_alloc

# Night orders from stores without night service (should be 0)
stray = base[(base.band == "night") & (~base.store_id.isin(night_store_ids))]

# ---- Refund sensitivity: refunded GMV also loses its margin ----
parent = base.drop_duplicates("order_id").set_index("order_id")
refunds = df[(df.row_type == "refund") & (df.parent_order_id.isin(parent.index))].copy()
refunds["band"] = refunds.parent_order_id.map(parent.band)
refunds["city"] = refunds.parent_order_id.map(parent.city)
refunds["margin_impact"] = GM * refunds.gmv  # gmv is negative

# ---- Output 1: margin by city and hour ----
by_hour = (base.groupby(["city", "hour"])
           .agg(orders=("order_id", "size"),
                avg_net_revenue=("net_revenue", "mean"),
                avg_rider_cost=("rider_cost", "mean"),
                avg_packaging=("packaging", "mean"),
                avg_night_store_cost=("night_store_alloc", "mean"),
                avg_margin=("margin", "mean"),
                total_margin=("margin", "sum"))
           .reset_index())
extra = (unallocated.groupby("city").cost_inr.sum().reset_index()
         .assign(hour="0-3 (no-order store-nights)", orders=0, avg_margin=np.nan,
                 total_margin=lambda x: -x.cost_inr))
extra = extra[["city", "hour", "orders", "total_margin", "avg_margin"]]
by_hour = pd.concat([by_hour, extra], ignore_index=True)
by_hour.to_csv(f"{OUT_DIR}/margin_by_hour_city.csv", index=False)

# ---- Output 2: night vs day summary ----
rows = []
for band in ["night", "day"]:
    b = base[base.band == band]
    n = len(b)
    total = b.margin.sum()
    unalloc = unalloc_total if band == "night" else 0.0
    net_total = total - unalloc
    ref = refunds.loc[refunds.band == band, "margin_impact"].sum()
    rows.append(dict(band=band, orders=n,
                     margin_per_order_allocated=total / n,
                     margin_per_order_incl_zero_nights=net_total / n,
                     total_margin_incl_zero_nights=net_total,
                     refund_margin_impact=ref,
                     margin_per_order_after_refunds=(net_total + ref) / n))
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/margin_summary_night_vs_day.csv", index=False)

# ---- Output 3: night margin by city (Q7) ----
city_rows = []
for city in sorted(base.city.unique()):
    b = base[(base.band == "night") & (base.city == city)]
    n = len(b)
    unalloc = unallocated.loc[unallocated.city == city, "cost_inr"].sum()
    net_total = b.margin.sum() - unalloc
    city_rows.append(dict(city=city, night_orders=n,
                          zero_order_store_nights=int((unallocated.city == city).sum()),
                          zero_order_cost=unalloc,
                          total_margin_incl_zero_nights=net_total,
                          margin_per_night_order=net_total / n))
night_city = pd.DataFrame(city_rows).sort_values("margin_per_night_order")
night_city.to_csv(f"{OUT_DIR}/night_margin_by_city.csv", index=False)

# ---- Output 4: store-night audit trail ----
calendar.sort_values(["date", "store_id"]).to_csv(f"{OUT_DIR}/store_night_costs.csv", index=False)

# ---- Print results ----
pd.set_option("display.width", 200)
summary = pd.read_csv(f"{OUT_DIR}/margin_summary_night_vs_day.csv")
print("Nights in calendar:", len(nights), "| night-enabled stores:", len(night_store_ids))
print("Store-nights:", len(calendar), "| zero-order store-nights:", len(unallocated))
print(f"Night store cost: allocated Rs {alloc_total:,.0f} + unallocated Rs {unalloc_total:,.0f} = Rs {calendar.cost_inr.sum():,.0f}")
print("Night orders from non-night stores:", len(stray))
print("\n== Night vs day ==")
print(summary.round(2).to_string(index=False))
print("\n== Night margin by city (Q7: most negative first) ==")
print(night_city.round(2).to_string(index=False))
print("\nWritten to outputs/: margin_by_hour_city.csv, margin_summary_night_vs_day.csv, "
      "night_margin_by_city.csv, store_night_costs.csv")