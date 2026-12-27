import json
import math
import os

import numpy as np
import pandas as pd

CLEAN_PATH = "data/processed/orders_clean.csv"
RAW_DIR = "data/raw"
OUT_DIR = "outputs"
LAUNCH = pd.Timestamp("2026-09-28")
os.makedirs(OUT_DIR, exist_ok=True)


def norm_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = b.mean() - a.mean()          # free minus control
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = diff / se
    return dict(control=a.mean(), free=b.mean(), diff=diff, ci_low=diff - 1.96 * se,
                ci_high=diff + 1.96 * se, p=norm_p(z))


def two_prop(x_c, n_c, x_f, n_f):
    p_c, p_f = x_c / n_c, x_f / n_f
    diff = p_f - p_c
    se_ci = math.sqrt(p_c * (1 - p_c) / n_c + p_f * (1 - p_f) / n_f)
    p_pool = (x_c + x_f) / (n_c + n_f)
    se_test = math.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_f))
    return dict(control=p_c, free=p_f, diff=diff, ci_low=diff - 1.96 * se_ci,
                ci_high=diff + 1.96 * se_ci, p=norm_p(diff / se_test))


# ---- Load ----
with open(f"{RAW_DIR}/cost_sheet.json") as f:
    cost = json.load(f)
GM, PACK, NIGHT_STORE = cost["gross_margin_on_goods"], cost["packaging_cost_per_order"], cost["night_store_cost_per_store_per_night_inr"]
rider = pd.read_csv(f"{RAW_DIR}/cost_rider_by_hour.csv")
RIDER = dict(zip(rider.hour, rider.rider_cost_per_order))
stores = pd.read_csv(f"{RAW_DIR}/stores.csv", dtype=str)
NIGHT_IDS = stores.loc[stores.night_enabled == "True", "store_id"].tolist()

ex = pd.read_csv(f"{RAW_DIR}/experiment_assignment.csv", dtype=str)
cu = pd.read_csv(f"{RAW_DIR}/customers.csv", dtype=str)
users = ex.merge(cu, on="customer_id", how="left").set_index("customer_id", drop=False)
users["signup"] = pd.to_datetime(users.signup_date)
users["free"] = (users.experiment_group == "free_delivery").astype(int)

df = pd.read_csv(CLEAN_PATH, dtype=str, keep_default_na=False)
for c in ["gmv", "discount", "delivery_fee"]:
    df[c] = df[c].astype(float)
df["ts"] = pd.to_datetime(df.created_at_ist)
df["hour"] = df.ts.dt.hour
df["date"] = df.ts.dt.normalize()
df["band"] = np.where(df.hour < 4, "night", "day")
df["week"] = ((df.date - LAUNCH).dt.days // 7 + 1)

orders = df[(df.row_type == "order") & (df.status == "DELIVERED")].copy()
pre = orders[orders.period == "pre_launch"]
post = orders[orders.period == "since_launch"].copy()
post["net_revenue"] = GM * (post.gmv - post.discount) + post.delivery_fee
post["rider"] = post.hour.map(RIDER)

# Store-night costs, allocated to delivered night orders (same method as margin_orders.py)
nights = pd.date_range(LAUNCH, df[df.row_type == "order"].ts.max().normalize(), freq="D")
cal = pd.MultiIndex.from_product([NIGHT_IDS, nights], names=["store_id", "date"]).to_frame(index=False)
cnt = post[post.band == "night"].groupby(["store_id", "date"]).size().rename("n").reset_index()
cal = cal.merge(cnt, how="left", on=["store_id", "date"]).fillna({"n": 0})
cal["per_order"] = np.where(cal.n > 0, NIGHT_STORE / np.maximum(cal.n, 1), 0.0)
post = post.merge(cal[["store_id", "date", "per_order"]], how="left", on=["store_id", "date"])
post["store_alloc"] = np.where(post.band == "night", post.per_order.fillna(0), 0.0)
post["margin"] = post.net_revenue - post.rider - PACK - post.store_alloc

# ---- User-level table ----
u = users.set_index("customer_id")
u["pre_orders"] = pre.groupby("customer_id").size().reindex(u.index).fillna(0)
u["pre_night"] = pre[pre.band == "night"].groupby("customer_id").size().reindex(u.index).fillna(0)
u["orders"] = post.groupby("customer_id").size().reindex(u.index).fillna(0)
u["night_orders"] = post[post.band == "night"].groupby("customer_id").size().reindex(u.index).fillna(0)
u["margin"] = post.groupby("customer_id").margin.sum().reindex(u.index).fillna(0)
u["any_order"] = (u.orders > 0).astype(int)
u["any_night"] = (u.night_orders > 0).astype(int)

c = u[u.free == 0]
f = u[u.free == 1]
n_c, n_f = len(c), len(f)

# ---- 1. Randomisation checks ----
exp_each = len(u) / 2
chi2_srm = (n_c - exp_each) ** 2 / exp_each + (n_f - exp_each) ** 2 / exp_each
srm_p = norm_p(math.sqrt(chi2_srm))  # 1 df chi-square p-value
ct = pd.crosstab(u.city, u.free)
exp_ct = np.outer(ct.sum(axis=1), ct.sum(axis=0)) / ct.values.sum()
chi2_city = ((ct.values - exp_ct) ** 2 / exp_ct).sum()


def chi2_sf_df3(x):
    # survival function for chi-square with 3 df
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


city_p = chi2_sf_df3(chi2_city)

bal = []
bal.append(dict(check="Sample ratio (expected 50/50)", control=n_c, free=n_f,
                diff=n_f - n_c, p=srm_p))
bal.append(dict(check="City mix (chi-square, 3 df)", control=np.nan, free=np.nan,
                diff=np.nan, p=city_p))
x = (c.signup - pd.Timestamp("2025-01-01")).dt.days
y = (f.signup - pd.Timestamp("2025-01-01")).dt.days
r = welch(x, y)
bal.append(dict(check="Signup date (days, mean)", control=r["control"], free=r["free"], diff=r["diff"], p=r["p"]))
for col, label in [("pre_orders", "Pre-launch orders per user"), ("pre_night", "Pre-launch night orders per user")]:
    r = welch(c[col], f[col])
    bal.append(dict(check=label, control=r["control"], free=r["free"], diff=r["diff"], p=r["p"]))
balance = pd.DataFrame(bal)

# ---- 2. Outcomes, since launch ----
res = []
r = two_prop(c.any_order.sum(), n_c, f.any_order.sum(), n_f)
res.append(dict(metric="Conversion: any order since launch (share of users)", **r, unit="pct points"))
r = two_prop(c.any_night.sum(), n_c, f.any_night.sum(), n_f)
res.append(dict(metric="Conversion: any night order since launch (share of users)", **r, unit="pct points"))
r = welch(c.orders, f.orders)
res.append(dict(metric="Frequency: delivered orders per user", **r, unit="orders"))
r = welch(c.night_orders, f.night_orders)
res.append(dict(metric="Frequency: night orders per user (Q12)", **r, unit="orders"))
po = post.merge(users[["free"]], left_on="customer_id", right_index=True)
pn = po[po.band == "night"]
r = welch(pn[pn.free == 0].gmv, pn[pn.free == 1].gmv)
res.append(dict(metric="AOV: night order GMV (INR)", **r, unit="INR"))
r = welch(po[po.free == 0].gmv, po[po.free == 1].gmv)
res.append(dict(metric="AOV: all order GMV (INR)", **r, unit="INR"))
r = welch(c.margin, f.margin)
res.append(dict(metric="Margin per user since launch (INR, allocated store cost)", **r, unit="INR"))
r = welch(po[po.free == 0].margin, po[po.free == 1].margin)
res.append(dict(metric="Margin per order, all orders (INR)", **r, unit="INR"))
outcomes = pd.DataFrame(res)
outcomes["lift_pct"] = np.where(outcomes.control != 0, outcomes["diff"] / outcomes.control * 100, np.nan)

# Delivery fee check for the free group
fee = po.groupby("free").agg(mean_fee=("delivery_fee", "mean"),
                             share_zero_fee=("delivery_fee", lambda s: (s == 0).mean()))

# ---- 3. Novelty: weekly night orders per user ----
rows = []
weeks = sorted(post.week.dropna().unique())
for w in weeks:
    pw = post[(post.week == w) & (post.band == "night")].groupby("customer_id").size()
    cw = u.index.to_series().map(pw).fillna(0)
    rc, rf = cw[u.free == 0], cw[u.free == 1]
    r = welch(rc, rf)
    rows.append(dict(week=int(w), control=r["control"], free=r["free"], diff=r["diff"],
                     ci_low=r["ci_low"], ci_high=r["ci_high"], p=r["p"]))
weekly = pd.DataFrame(rows)

# Trend in the weekly difference: OLS slope of diff on week
X = np.column_stack([np.ones(len(weekly)), weekly.week.values])
beta, *_ = np.linalg.lstsq(X, weekly["diff"].values, rcond=None)
resid = weekly["diff"].values - X @ beta
s2 = resid @ resid / (len(weekly) - 2)
se_slope = math.sqrt(s2 / ((weekly.week - weekly.week.mean()) ** 2).sum())
slope = beta[1]
trend = dict(slope_per_week=slope, ci_low=slope - 1.96 * se_slope, ci_high=slope + 1.96 * se_slope,
             p=norm_p(slope / se_slope))

# Adjusted lift: night orders per user on free-delivery flag and signup date
X = np.column_stack([np.ones(len(u)), u.free.values, (u.signup - pd.Timestamp("2025-01-01")).dt.days.values])
y = u.night_orders.values
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
s2 = resid @ resid / (len(y) - 3)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
adj = dict(effect=beta[1], ci_low=beta[1] - 1.96 * se[1], ci_high=beta[1] + 1.96 * se[1])

# ---- Outputs ----
balance.to_csv(f"{OUT_DIR}/ab_balance_checks.csv", index=False)
outcomes.to_csv(f"{OUT_DIR}/ab_outcomes.csv", index=False)
weekly.to_csv(f"{OUT_DIR}/ab_weekly_novelty.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
print("== Randomisation ==")
print(balance.to_string(index=False))
print("\n== Outcomes since launch (free minus control) ==")
print(outcomes.to_string(index=False))
print("\n== Delivery fee by group ==")
print(fee.to_string())
print("\n== Weekly novelty: night orders per user ==")
print(weekly.to_string(index=False))
print("\n== Trend in weekly difference ==")
print({k: round(float(v), 6) for k, v in trend.items()})
print("\n== Night orders per user, adjusted for signup date ==")
print({k: round(float(v), 4) for k, v in adj.items()})
print("\nWritten: outputs/ab_balance_checks.csv, ab_outcomes.csv, ab_weekly_novelty.csv")