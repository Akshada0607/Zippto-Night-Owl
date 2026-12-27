import math
import os

import numpy as np
import pandas as pd

CLEAN_PATH = "data/processed/orders_clean.csv"
RAW_DIR = "data/raw"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CLEAN_PATH, dtype=str, keep_default_na=False)
df["ts"] = pd.to_datetime(df.created_at_ist)
df["hour"] = df.ts.dt.hour
df["band"] = np.where(df.hour < 4, "night", "day")

orders = df[(df.row_type == "order") & (df.status == "DELIVERED")]
pre = orders[orders.period == "pre_launch"]
post = orders[orders.period == "since_launch"]

customers = pd.read_csv(f"{RAW_DIR}/customers.csv", dtype=str)
all_ids = customers.customer_id
night_users = set(post[post.band == "night"].customer_id)
is_night_user = pd.Series(all_ids.isin(list(night_users)).values, index=all_ids.values)


def per_user(d, band):
    return d[d.band == band].groupby("customer_id").size().reindex(all_ids.values).fillna(0)


pre_day = per_user(pre, "day")
post_day = per_user(post, "day")

rows = []
for label, mask in [("Night buyers", is_night_user), ("Never ordered at night", ~is_night_user)]:
    rows.append(dict(group=label, users=int(mask.sum()),
                     pre_launch_day_orders_per_user=pre_day[mask].mean(),
                     since_launch_day_orders_per_user=post_day[mask].mean()))
table = pd.DataFrame(rows)

# Pre-launch gap: night buyers minus others, before night service existed
a, b = pre_day[is_night_user], pre_day[~is_night_user]
gap = a.mean() - b.mean()
se = math.sqrt(a.var() / len(a) + b.var() / len(b))
gap_row = dict(comparison="Pre-launch day orders per user, night buyers minus others",
               difference=gap, ci_low=gap - 1.96 * se, ci_high=gap + 1.96 * se,
               p=math.erfc(abs(gap / se) / math.sqrt(2)))

# Within night buyers: do more night orders go with more day orders?
nu = post[post.customer_id.isin(night_users)]
ids = list(night_users)
n_night = nu[nu.band == "night"].groupby("customer_id").size().reindex(ids).fillna(0)
n_day = nu[nu.band == "day"].groupby("customer_id").size().reindex(ids).fillna(0)
corr = float(np.corrcoef(n_night, n_day)[0, 1])

table.to_csv(f"{OUT_DIR}/bonus_day_orders.csv", index=False)
pd.DataFrame([gap_row]).to_csv(f"{OUT_DIR}/bonus_day_orders_gap.csv", index=False)

pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
print("\n" + pd.DataFrame([gap_row]).round(4).to_string(index=False))
print(f"\nCorrelation between night and day orders among night buyers: {corr:.3f}")
print("Written: outputs/bonus_day_orders.csv, outputs/bonus_day_orders_gap.csv")