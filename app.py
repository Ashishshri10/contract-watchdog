"""
Federal Contract Watchdog — Streamlit Dashboard

Run with: streamlit run app.py
Requires data/scored_contracts.csv (produced by train_model.py).
"""
import os
import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = "data/scored_contracts.csv"

st.set_page_config(page_title="Federal Contract Watchdog", layout="wide", page_icon="🔍")


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


st.title("🔍 Federal Contract Watchdog")
st.caption(
    "AI-flagged spending anomalies from real federal contract award data "
    "([USAspending.gov](https://www.usaspending.gov))"
)

if not os.path.exists(DATA_PATH):
    st.error(
        f"Couldn't find `{DATA_PATH}`. Run `python3 clean_and_engineer.py` "
        "then `python3 train_model.py` first to generate it."
    )
    st.stop()

df = load_data(DATA_PATH)

with st.expander("ℹ️ About this dashboard", expanded=False):
    st.markdown(
        """
        Every year, governments award billions of dollars in contracts. A small
        number are priced far outside the norm compared to similar contracts —
        and almost nobody has time to manually audit them.

        This dashboard uses an **Isolation Forest** (an unsupervised anomaly
        detection model — it needs no labeled "fraud/not fraud" data to learn
        what's unusual) to flag contracts that stand out from their peers on:

        - **Price vs. peer median** — how many times larger the contract is
          than the median for similar contracts in the same agency and industry
        - **Vendor concentration** — how much of an agency's total spend goes
          to one vendor
        - **Contract duration**

        A flag isn't proof of wrongdoing — it's a starting point for a human
        reviewer to look closer.
        """
    )

# ---- Sidebar filters ----------------------------------------------------
st.sidebar.header("Filters")
agencies = ["All"] + sorted(df["Awarding Agency"].dropna().unique().tolist())
agency = st.sidebar.selectbox("Agency", agencies)
show_only_outliers = st.sidebar.checkbox("Show only flagged outliers", value=True)

filtered = df.copy()
if agency != "All":
    filtered = filtered[filtered["Awarding Agency"] == agency]

scope_total_flagged = int(filtered["is_outlier"].sum())
scope_total_value = filtered["Award Amount"].sum()

if show_only_outliers:
    filtered = filtered[filtered["is_outlier"]]

# ---- Top metrics ----------------------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Contracts shown", f"{len(filtered):,}")
col2.metric("Flagged outliers (in scope)", f"{scope_total_flagged:,}")
col3.metric("Total value (in scope)", f"${scope_total_value:,.0f}")

st.divider()

if filtered.empty:
    st.info("No contracts match the current filters. Try a different agency or uncheck 'Show only flagged outliers'.")
    st.stop()

# ---- Scatter chart ---------------------------------------------------------
st.subheader("Price vs. Peer Median")
fig = px.scatter(
    filtered,
    x="price_vs_peer_median",
    y="Award Amount",
    color="is_outlier",
    hover_data=["Recipient Name", "Awarding Agency", "NAICS: description"],
    color_discrete_map={True: "#B3261E", False: "#44546A"},
    labels={
        "price_vs_peer_median": "Price ÷ Peer Median",
        "Award Amount": "Award Amount ($)",
        "is_outlier": "Flagged",
    },
    log_y=True,
    log_x=True,
)
fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

# ---- Table ------------------------------------------------------------------
st.subheader("Contracts")
display_cols = [
    c
    for c in [
        "Recipient Name",
        "Awarding Agency",
        "NAICS: description",
        "Award Amount",
        "price_vs_peer_median",
        "vendor_share_of_agency",
        "is_outlier",
    ]
    if c in filtered.columns
]
table_df = filtered[display_cols].sort_values("price_vs_peer_median", ascending=False)
st.dataframe(table_df, use_container_width=True, height=320)

csv_bytes = table_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download this table as CSV",
    data=csv_bytes,
    file_name="flagged_contracts.csv",
    mime="text/csv",
)

# ---- Drill-down ---------------------------------------------------------------
st.subheader("Why was a contract flagged?")
recipient_options = filtered["Recipient Name"].dropna().unique().tolist()
selected_vendor = st.selectbox("Pick a contract by recipient name", recipient_options)
row = filtered[filtered["Recipient Name"] == selected_vendor].iloc[0]

flag_label = "🚩 Flagged as an outlier" if row.get("is_outlier", False) else "✅ Within normal range"

st.markdown(
    f"""
**{row['Recipient Name']}** — {row['Awarding Agency']}
&nbsp;&nbsp;·&nbsp;&nbsp;**{flag_label}**

- Contract value: **${row['Award Amount']:,.0f}**
- This is **{row['price_vs_peer_median']:.1f}×** the median for similar contracts
  ({row.get('NAICS: description', 'N/A')})
- This vendor holds **{row['vendor_share_of_agency']*100:.1f}%** of this
  agency's total spend in this dataset
- Duration: **{row['duration_days']:.0f} days**
"""
)
