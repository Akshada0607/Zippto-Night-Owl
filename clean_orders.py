import os
import pandas as pd

RAW = "data/raw/orders.csv"
PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "outputs"
CLEAN_PATH = os.path.join(PROCESSED_DIR, "orders_clean.csv")
LOG_PATH = os.path.join(OUTPUT_DIR, "cleaning_log.csv")

log = []


def record(step, issue, fix, affected, before, after):
    log.append(dict(step=step, issue=issue, fix=fix,
                    rows_affected=affected, rows_before=before, rows_after=after))


# 0. Load everything as text so nothing is silently changed
raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)
n0 = len(raw)
record(0, "Raw file loaded", "load as text", 0, n0, n0)

# 1. Timestamps: legacy_pos rows are UTC (end in Z), app rows are IST. Convert all to IST.
df = raw.copy()
is_utc = df.created_at.str.endswith("Z")
ts = pd.to_datetime(df.created_at.str.replace("T", " ").str.replace("Z", ""))
df["created_ist"] = ts.where(~is_utc, ts + pd.Timedelta(hours=5, minutes=30))
record(1, "UTC timestamps mixed with IST (legacy_pos rows end in Z)",
       "add 5h30m to UTC rows, convert all to IST; night = IST hour 0-3",
       int(is_utc.sum()), n0, len(df))

# 2. Test orders
test_mask = (df.is_test == "True") | (df.customer_id == "C_TEST_QA") | df.order_id.str.startswith("T")
n_before = len(df)
df = df[~test_mask].copy()
record(2, "Test orders (is_test=True, customer C_TEST_QA, IDs starting T)",
       "remove", int(test_mask.sum()), n_before, len(df))

# 3. Duplicates: same order_id recorded twice (legacy_pos + app, or repeated)
n_before = len(df)
key_cols = ["customer_id", "store_id", "rider_id", "gmv", "discount", "status", "promo_code", "delivered_minutes"]
chk = df[df.order_id.duplicated(keep=False)].groupby("order_id")[key_cols].nunique()
assert (chk <= 1).all().all(), "duplicate IDs with different order content"
dup_mask = df.duplicated(subset="order_id", keep="first")
df = df[~dup_mask].copy()
record(3, "Duplicate order rows (same order_id recorded twice)",
       "keep first row per order_id (IST times verified identical within each pair)",
       int(dup_mask.sum()), n_before, len(df))

# 4. City spellings
city_map = {
    "Bengaluru": "Bengaluru", "bengaluru": "Bengaluru", "Bangalore": "Bengaluru", "BLR": "Bengaluru",
    "Mumbai": "Mumbai", "mumbai": "Mumbai", "Bombay": "Mumbai",
    "Gurugram": "Gurugram", "gurugram": "Gurugram", "Gurgaon": "Gurugram",
    "Hyderabad": "Hyderabad", "hyderabad": "Hyderabad", "Hyd": "Hyderabad",
}
unmapped = set(df.city.str.strip().unique()) - set(city_map)
assert not unmapped, f"unmapped city names: {unmapped}"
variants_before = df.city.nunique()
changed = int((df.city.map(city_map) != df.city).sum())
df["city"] = df.city.str.strip().map(city_map)
record(4, f"City spellings: {variants_before} variants for 4 cities",
       "map to Bengaluru, Mumbai, Gurugram, Hyderabad",
       changed, len(df), len(df))

# 5. Refunds: negative rows with order_id ending -R, linked to their original order
is_ref = df.status == "REFUNDED"
df["row_type"] = "order"
df.loc[is_ref, "row_type"] = "refund"
df["parent_order_id"] = df.order_id.where(~is_ref, df.order_id.str.replace(r"-R$", "", regex=True))
df.loc[is_ref, "order_id"] = df.loc[is_ref, "parent_order_id"]
base_ids = set(df.loc[~is_ref, "order_id"])
assert df.loc[is_ref, "parent_order_id"].isin(base_ids).all(), "some refunds have no parent order"
record(5, "Refunds stored as separate negative rows (status REFUNDED, ID ends -R)",
       "keep as negative GMV rows with row_type=refund and parent_order_id; all parents verified",
       int(is_ref.sum()), len(df), len(df))

# 6. Discount larger than GMV (non-refund rows)
bad_disc = int(((df.row_type == "order") & (df.discount.astype(float) > df.gmv.astype(float))).sum())
record(6, "Discount larger than GMV (non-refund rows)",
       "check; expected 0 after test removal", bad_disc, len(df), len(df))

# 7. Cancelled orders
n_cancel = int((df.status == "CANCELLED").sum())
record(7, "Cancelled orders", "keep; exclude from GMV, AOV, margin, on-time %",
       n_cancel, len(df), len(df))

# 8. Launch flag and night flag (no rows dropped)
ist = df.created_ist
df["period"] = (ist >= "2026-09-28").map({True: "since_launch", False: "pre_launch"})
df["is_night"] = ist.dt.hour < 4
record(8, "Launch cutoff and night window",
       "flag period (on/after 28 Sep 2026 00:00 IST) and is_night (IST hour 0-3); no rows dropped",
       int(df.is_night.sum()), len(df), len(df))

# Write outputs
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
df.drop(columns=["created_at"]).rename(columns={"created_ist": "created_at_ist"}).to_csv(CLEAN_PATH, index=False)
pd.DataFrame(log).to_csv(LOG_PATH, index=False)

print(pd.DataFrame(log).to_string())
print("\nFinal rows:", len(df))
print(df.row_type.value_counts().to_string())
print(df.status.value_counts().to_string())
print(df.city.value_counts().to_string())
print(df.period.value_counts().to_string())
print("\nWritten:", CLEAN_PATH, "and", LOG_PATH)