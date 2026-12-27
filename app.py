from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "outputs" / "dashboard_orders.csv.gz"

st.set_page_config(page_title="Zippto Night Owl dashboard", layout="wide")


@st.cache_data
def load():
    d = pd.read_csv(DATA, parse_dates=["date"])
    d["week"] = d.week.astype(int)
    d["hour"] = d.hour.astype(int)
    return d


def grouped_summary(d, keys):
    stats = d.groupby(keys).agg(
        orders=("order_id", "size"),
        gmv=("gmv", "sum"),
        aov=("gmv", "mean"),
        margin_per_order=("margin", "mean"),
        on_time_pct=("on_time", lambda s: s.mean() * 100),
    ).reset_index()
    cust = d.groupby(keys + ["customer_id"]).size().rename("n").reset_index()
    rep = cust.groupby(keys).agg(
        customers=("customer_id", "size"),
        repeaters=("n", lambda s: (s >= 2).sum()),
    ).reset_index()
    rep["repeat_rate_pct"] = rep.repeaters / rep.customers * 100
    return stats.merge(rep[keys + ["customers", "repeat_rate_pct"]], on=keys)


df = load()

st.title("Zippto Night Owl: night vs day")
st.caption("Delivered orders since launch (28 Sep to 22 Nov 2026), IST. "
           "Margin includes allocated night store cost. Repeat rate = share of customers in the selection "
           "with 2 or more orders in the selection.")

# ---- Filters ----
st.sidebar.header("Filters")
cities = sorted(df.city.unique())
weeks = sorted(df.week.unique())
city_sel = st.sidebar.multiselect("City", cities, default=cities)
band_sel = st.sidebar.multiselect("Hour band", ["day", "night"], default=["day", "night"])
week_sel = st.sidebar.multiselect("Week since launch", weeks, default=weeks)
group_sel = st.sidebar.multiselect("Experiment group", ["control", "free_delivery"],
                                   default=["control", "free_delivery"])

f = df[df.city.isin(city_sel) & df.band.isin(band_sel)
       & df.week.isin(week_sel) & df.experiment_group.isin(group_sel)]
if f.empty:
    st.warning("No orders match these filters.")
    st.stop()

# ---- Headline numbers ----
total = grouped_summary(f.assign(_all=1), ["_all"]).iloc[0]
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Orders", f"{int(total.orders):,}")
k2.metric("GMV (₹ crore)", f"{total.gmv / 1e7:,.2f}")
k3.metric("AOV (₹)", f"{total.aov:,.0f}")
k4.metric("Margin per order (₹)", f"{total.margin_per_order:,.2f}")
k5.metric("Repeat rate", f"{total.repeat_rate_pct:,.1f}%")
k6.metric("On-time", f"{total.on_time_pct:,.1f}%")

# ---- Drill-down table ----
st.subheader("Drill-down")
DIMENSIONS = {"City": "city", "Hour band": "band", "Week": "week",
              "Hour of day": "hour", "Experiment group": "experiment_group"}
c1, c2 = st.columns(2)
dim1 = c1.selectbox("Group by", list(DIMENSIONS), index=0)
dim2_options = ["None"] + [k for k in DIMENSIONS if k != dim1]
dim2 = c2.selectbox("Drill down by (optional)", dim2_options, index=0)
keys = [DIMENSIONS[dim1]] + ([DIMENSIONS[dim2]] if dim2 != "None" else [])

table = grouped_summary(f, keys)
table = table.round({"gmv": 0, "aov": 2, "margin_per_order": 2, "on_time_pct": 1,
                     "repeat_rate_pct": 1})
st.dataframe(table, hide_index=True, width="stretch")

# ---- Trends ----
st.subheader("Weekly trend: night vs day")
wk = grouped_summary(f, ["week", "band"])
left, right = st.columns(2)
left.markdown("**Margin per order (₹)**")
left.line_chart(wk.pivot(index="week", columns="band", values="margin_per_order"))
right.markdown("**Orders**")
right.bar_chart(wk.pivot(index="week", columns="band", values="orders"))

st.caption("Night = 00:00 to 03:59 IST. Experiment group membership is fixed per customer from the randomised assignment.")
