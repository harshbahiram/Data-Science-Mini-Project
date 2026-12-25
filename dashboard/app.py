"""NYC Airbnb 2019: inventory, pricing, geography and statistical dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

st.set_page_config(
    page_title="NYC Airbnb | 2019 Market Analysis",
    page_icon="🏙️",
    layout="wide",
)

BOROUGH = "neighbourhood_group"
ROOM = "room_type"
COLORS = ["#147D79", "#284C70", "#D98747", "#8B70B3", "#6495AD"]
METRICS = {
    "price": "Nightly price",
    "minimum_nights": "Minimum nights",
    "number_of_reviews": "Review count",
    "reviews_per_month": "Monthly reviews",
    "calculated_host_listings_count": "Host listings",
    "availability_365": "Available days",
}
EXPORT_COLUMNS = [
    BOROUGH, "neighbourhood", ROOM, "price", "minimum_nights",
    "number_of_reviews", "reviews_per_month", "last_review",
    "calculated_host_listings_count", "availability_365",
]


def find_data():
    """Use the original CSV to match the notebook's two analysis populations."""
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "data" / "raw" / "AB_NYC_2019.csv",
        here.parent / "data" / "AB_NYC_2019.csv",
        here.parent / "AB_NYC_2019.csv",
        here / "AB_NYC_2019.csv",
        Path.cwd() / "data" / "raw" / "AB_NYC_2019.csv",
        Path.cwd() / "data" / "AB_NYC_2019.csv",
        Path.cwd() / "AB_NYC_2019.csv",
    ]
    return next((path for path in candidates if path.is_file()), None)


@st.cache_data
def load_data(path, modified_ns):
    """Cache the snapshot; preserve undefined review rates and zero prices."""
    df = pd.read_csv(path)
    required = set(EXPORT_COLUMNS) | {"id", "host_id", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    df["last_review"] = pd.to_datetime(df["last_review"], errors="coerce")
    return df


def filter_data(df, boroughs, neighbourhoods, rooms, price_range,
                availability_range, include_zero):
    """Price bounds apply to paid listings; zero prices are optional inventory."""
    low, high = price_range
    price_mask = (df["price"] > 0) & df["price"].between(low, high)
    if include_zero:
        price_mask |= df["price"].eq(0)
    return df.loc[
        df[BOROUGH].isin(boroughs)
        & df["neighbourhood"].isin(neighbourhoods)
        & df[ROOM].isin(rooms)
        & df["availability_365"].between(*availability_range)
        & price_mask
    ].copy()


def price_stats(df):
    """Positive prices only, retaining statistical outliers."""
    prices = df.loc[df["price"] > 0, "price"]
    if prices.empty:
        return None
    q1, q3 = prices.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = ~prices.between(low, high)
    return {
        "count": len(prices), "mean": prices.mean(), "median": prices.median(),
        "q1": q1, "q3": q3, "low": low, "high": high,
        "outliers": int(flagged.sum()), "outlier_rate": flagged.mean() * 100,
    }


def room_test(priced):
    groups = [group["price"].to_numpy() for _, group in priced.groupby(ROOM)
              if len(group) >= 5]
    if len(groups) < 2 or np.unique(np.concatenate(groups)).size < 2:
        return None
    H, p = stats.kruskal(*groups)
    n, k = sum(map(len, groups)), len(groups)
    return H, p, k - 1, max(0, (H - k + 1) / (n - k)), n


def plot(fig, height=380):
    """Apply consistent styling to every interactive Plotly figure."""
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=35, b=12),
        colorway=COLORS, legend_title_text="", font=dict(size=12),
        hoverlabel=dict(namelength=-1),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def money(value):
    return f"${value:,.2f}" if pd.notna(value) else "—"


st.title("NYC Airbnb Market Analysis")
st.caption("2019 snapshot · Five boroughs · Nightly asking prices in USD")

path = find_data()
if path is None:
    st.error("Dataset not found. Place AB_NYC_2019.csv in data/raw/ or data/.")
    st.stop()
try:
    raw = load_data(str(path), path.stat().st_mtime_ns)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to load dataset: {exc}")
    st.stop()

# Sidebar controls apply to every dashboard tab.
st.sidebar.header("Filter listings")
all_boroughs = sorted(raw[BOROUGH].dropna().unique().tolist())
boroughs = st.sidebar.multiselect("Borough", all_boroughs, default=all_boroughs)
all_neighbourhoods = sorted(raw.loc[raw[BOROUGH].isin(boroughs),
                                    "neighbourhood"].dropna().unique().tolist())
# Empty neighbourhood selection means all neighbourhoods in selected boroughs.
selected_neighbourhoods = st.sidebar.multiselect("Neighbourhood", all_neighbourhoods,
                                                   help="Leave empty for all.")
neighbourhoods = selected_neighbourhoods or all_neighbourhoods
all_rooms = sorted(raw[ROOM].dropna().unique().tolist())
rooms = st.sidebar.multiselect("Room type", all_rooms, default=all_rooms)
positive = raw.loc[raw["price"] > 0, "price"]
if positive.empty:
    st.error("No positive prices are present in the CSV.")
    st.stop()
min_price, max_price = int(positive.min()), int(positive.max())
if min_price == max_price:
    price_range = (min_price, max_price)
else:
    price_range = st.sidebar.slider("Nightly price (USD)", min_price, max_price,
                                    (min_price, max_price))
availability_range = st.sidebar.slider("Available days", 0, 365, (0, 365))
include_zero = st.sidebar.checkbox("Include zero-price listings in inventory", True,
    help="Zero prices remain excluded from price statistics, regardless of this setting.")

df = filter_data(raw, boroughs, neighbourhoods, rooms, price_range,
                 availability_range, include_zero)
priced = df.loc[df["price"] > 0].copy()
summary = price_stats(df)
st.sidebar.caption(f"{len(df):,} of {len(raw):,} source listings selected")

if df.empty:
    st.warning("No listings match the selected filters. Adjust the sidebar.")
    st.stop()

# Download section
st.sidebar.divider()
st.sidebar.header("Download Files")

# Download filtered dataset
st.sidebar.download_button(
    label="Download Filtered Dataset",
    data=df[EXPORT_COLUMNS].to_csv(index=False).encode("utf-8"),
    file_name="filtered_airbnb_data.csv",
    mime="text/csv",
    use_container_width=True,
    key="download_filtered_sidebar"
)

# Download complete analytical dataset
st.sidebar.download_button(
    label="Download Complete Dataset",
    data=raw[EXPORT_COLUMNS].to_csv(index=False).encode("utf-8"),
    file_name="nyc_airbnb_data.csv",
    mime="text/csv",
    use_container_width=True,
    key="download_complete_sidebar"
)

# Download descriptive statistical report
st.sidebar.download_button(
    label="Download Statistical Report",
    data=priced[list(METRICS)].describe().T.to_csv().encode("utf-8"),
    file_name="statistical_report.csv",
    mime="text/csv",
    use_container_width=True,
    disabled=priced.empty,
    key="download_statistics_sidebar"
)

# Inventory KPIs use all selected listings; price KPIs use positive prices only.
cols = st.columns(5)
cols[0].metric("Listings", f"{len(df):,}")
cols[1].metric("Unique hosts", f"{df['host_id'].nunique():,}")
cols[2].metric("Median nightly price", money(priced["price"].median()))
cols[3].metric("Mean nightly price", money(priced["price"].mean()))
cols[4].metric("Mean availability", f"{df['availability_365'].mean():.0f} days")
st.caption(f"Pricing sample: {len(priced):,} positive-price listings. "
           f"Zero-price inventory: {df['price'].eq(0).sum():,}.")

overview, pricing, geography, hosts, statistical, download = st.tabs([
    "Overview", "Pricing", "Geography", "Hosts & Reviews", "Statistics", "Data & Notes"
])

with overview:
    left, right = st.columns(2)
    with left:
        st.subheader("Listings by borough")
        counts = df.groupby(BOROUGH).size().reset_index(name="Listings")
        plot(px.bar(counts.sort_values("Listings"), x="Listings", y=BOROUGH,
                    orientation="h", color_discrete_sequence=[COLORS[0]],
                    labels={BOROUGH: "Borough"}, text_auto=True))
    with right:
        st.subheader("Room type distribution")
        room_counts = df.groupby(ROOM).size().reset_index(name="Listings")
        plot(px.bar(room_counts.sort_values("Listings"), x="Listings", y=ROOM,
                    orientation="h", color_discrete_sequence=[COLORS[1]],
                    labels={ROOM: "Room type"}, text_auto=True))
    st.subheader("Borough and room type composition")
    composition = df.groupby([BOROUGH, ROOM]).size().reset_index(name="Listings")
    plot(px.bar(composition, x=BOROUGH, y="Listings", color=ROOM,
                color_discrete_sequence=COLORS, labels={BOROUGH: "Borough", ROOM: "Room type"}))

with pricing:
    if summary is None:
        st.info("No positive prices match these filters.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Middle 50% of prices", f"${summary['q1']:,.0f}–${summary['q3']:,.0f}")
        c2.metric("IQR outliers", f"{summary['outliers']:,}")
        c3.metric("Outlier share", f"{summary['outlier_rate']:.1f}%")
        st.caption("IQR bounds are recalculated for the filtered positive-price sample; "
                   "flagged prices are retained.")
        left, right = st.columns(2)
        with left:
            st.subheader("Nightly price distribution")
            zoom = st.checkbox("Show prices up to $500", value=True)
            visible = priced.loc[priced.price <= 500] if zoom else priced
            if visible.empty:
                st.info("No prices in the displayed range.")
            else:
                fig = px.histogram(visible, x="price", nbins=50,
                                   labels={"price": "USD per night"},
                                   color_discrete_sequence=[COLORS[0]])
                if not zoom or summary["median"] <= 500:
                    fig.add_vline(x=summary["median"], line_color=COLORS[1],
                                  annotation_text="Median")
                if not zoom or summary["mean"] <= 500:
                    fig.add_vline(x=summary["mean"], line_color=COLORS[2],
                                  annotation_text="Mean")
                plot(fig)
            if zoom:
                st.caption(f"{len(priced)-len(visible):,} higher-price listings omitted from this chart only.")
        with right:
            st.subheader("Price spread by room type")
            plot(px.box(priced, x=ROOM, y="price", color=ROOM, log_y=True,
                        points="outliers", color_discrete_sequence=COLORS,
                        labels={ROOM: "Room type", "price": "USD per night (log scale)"}))
        st.subheader("Median price by borough and room type")
        medians = priced.groupby([BOROUGH, ROOM])["price"].median().reset_index()
        plot(px.bar(medians, x=BOROUGH, y="price", color=ROOM, barmode="group",
                    color_discrete_sequence=COLORS,
                    labels={BOROUGH: "Borough", ROOM: "Room type", "price": "Median price (USD)"}))
        st.caption("Compare similar room types across boroughs; property size and amenities are unknown.")

with geography:
    st.subheader("Geographical listing concentration")
    # Aggregate locations into roughly kilometre-scale coordinate cells.
    geo = df.dropna(subset=["latitude", "longitude"]).copy()
    geo["Latitude"] = geo["latitude"].round(2)
    geo["Longitude"] = geo["longitude"].round(2)
    geo = geo.groupby([BOROUGH, "Latitude", "Longitude"]).size().reset_index(name="Listings")
    # Hide sparse cells to avoid exposing individual listing locations.
    hidden = geo.loc[geo["Listings"] < 5, "Listings"].sum()
    geo = geo.loc[geo["Listings"] >= 5]
    if geo.empty:
        st.info("No coordinate cells meet the minimum five-listing threshold.")
    else:
        fig = px.scatter(geo, x="Longitude", y="Latitude", size="Listings",
                         color=BOROUGH, size_max=32, opacity=0.75,
                         color_discrete_sequence=COLORS, labels={BOROUGH: "Borough"})
        fig.update_yaxes(scaleanchor="x", scaleratio=1 / np.cos(np.radians(40.7)))
        plot(fig, height=510)
    st.caption(f"Rounded coordinate cells; {hidden:,} listings in sparse cells hidden. "
               "This is a location scatter map, not a street-level map.")
    st.subheader("Top neighbourhoods by listing count")
    areas = df.groupby([BOROUGH, "neighbourhood"]).size().reset_index(name="Listings")
    areas = areas.nlargest(15, "Listings").sort_values("Listings")
    areas["Area"] = areas["neighbourhood"] + " · " + areas[BOROUGH]
    plot(px.bar(areas, x="Listings", y="Area", orientation="h",
                color=BOROUGH, color_discrete_sequence=COLORS), height=480)

with hosts:
    left, right = st.columns(2)
    with left:
        st.subheader("Listings by host type")
        host_types = np.where(df["calculated_host_listings_count"] == 1,
                              "Single-listing host", "Multi-listing host")
        distribution = pd.Series(host_types).value_counts().rename_axis("Host type").reset_index(name="Listings")
        plot(px.bar(distribution, x="Host type", y="Listings",
                    color_discrete_sequence=[COLORS[0]], text_auto=True))
        st.caption("Classification uses the reported host listing count, not professional status.")
    with right:
        st.subheader("Availability by room type")
        plot(px.box(df, x=ROOM, y="availability_365", color=ROOM,
                    color_discrete_sequence=COLORS, points=False,
                    labels={ROOM: "Room type", "availability_365": "Available days"}))
        st.caption("Unavailable days may be booked or blocked. Availability is not occupancy.")
    st.subheader("Review activity")
    a, b = st.columns(2)
    with a:
        reviewed = pd.Series(np.where(df["number_of_reviews"] > 0, "Reviewed", "Not reviewed"))
        review_counts = reviewed.value_counts().rename_axis("Review status").reset_index(name="Listings")
        plot(px.bar(review_counts, x="Review status", y="Listings",
                    color_discrete_sequence=[COLORS[1]], text_auto=True))
    with b:
        plot(px.histogram(df, x="number_of_reviews", nbins=40,
                          labels={"number_of_reviews": "Total reviews"},
                          color_discrete_sequence=[COLORS[0]]))
    st.caption(f"Monthly review rate is undefined for {df['reviews_per_month'].isna().sum():,} "
               "selected listings; no fabricated rates are used.")

with statistical:
    st.subheader("Descriptive statistics")
    if priced.empty:
        st.info("No positive-price listings available for statistical analysis.")
    else:
        x = priced[list(METRICS)].rename(columns=METRICS)
        table = x.describe().T.rename(columns={"50%": "Median"})
        table["IQR"] = table["75%"] - table["25%"]
        table["Skewness"] = x.skew()
        st.dataframe(table.round(2), use_container_width=True)

        st.subheader("Correlation analysis")
        method = st.radio("Correlation method", ["Spearman", "Pearson"], horizontal=True)
        corr = x.corr(method=method.lower())
        if len(x) < 2:
            st.info("At least two observations are needed for correlation.")
        else:
            plot(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                           text_auto=".2f", aspect="auto"), height=460)
        pairs = pd.DataFrame({
            "Valid pairs": x.notna().sum(),
            "Price correlation": corr["Nightly price"],
        }).drop("Nightly price")
        st.dataframe(pairs.round(3), use_container_width=True)
        st.caption("Pairwise complete observations; undefined correlations may occur for constant "
                   "variables or very small groups. Association does not establish causation.")

        st.subheader("Kruskal–Wallis room-type comparison")
        result = room_test(priced)
        if result is None:
            st.info("At least two room types with five or more observations each and varying prices are required.")
        else:
            H, p, dof, eta, n = result
            c1, c2, c3 = st.columns(3)
            c1.metric("H statistic", f"{H:,.2f}")
            c2.metric("p-value", "< 0.001" if p < 0.001 else f"{p:.4f}")
            c3.metric("Rank-based η² (H)", f"{eta:.3f}")
            st.write("Reject the null hypothesis at α = 0.05." if p < 0.05
                     else "Insufficient evidence to reject the null hypothesis at α = 0.05.")
            st.caption(f"n = {n:,}; df = {dof}. Exploratory test on selected groups with at least "
                       "five observations. It does not identify individual pair differences or "
                       "control for location. Listings belonging to one host may not be independent.")

with download:
    st.subheader("Filtered analytical dataset")
    st.caption("Export excludes host and listing names, IDs and exact coordinates.")
    export = df[EXPORT_COLUMNS].copy()
    st.dataframe(export.head(100), use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV", export.to_csv(index=False).encode("utf-8"),
                       file_name="nyc_airbnb_filtered.csv", mime="text/csv")
    st.subheader("Data quality and scope")
    source_summary = pd.DataFrame({
        "Metric": ["Source listings", "Unique listing IDs", "Exact duplicate rows",
                   "Zero-price listings", "Missing monthly reviews", "Missing latest review dates"],
        "Value": [len(raw), raw["id"].nunique(), raw.duplicated().sum(),
                  raw["price"].eq(0).sum(), raw["reviews_per_month"].isna().sum(),
                  raw["last_review"].isna().sum()],
    })
    st.dataframe(source_summary, use_container_width=True, hide_index=True)
    st.markdown("""
**Interpretation and limitations**

- Historical 2019 snapshot; do not treat the figures as current prices.
- Listing prices are asking prices, not realized revenue or complete travel costs.
- Review counts are imperfect indicators of guest activity; missing monthly rates remain undefined.
- Listings with positive prices enter price analysis; zero prices are inventory only.
- Statistical outliers are retained, and the median is reported alongside the mean.
- Location and room type comparisons do not account for amenities, property size or selection bias.
- Aggregate geography and omit direct identifiers when sharing analytical exports.

**Recommendations:** Travelers can compare median prices within the same room type and borough.
Hosts can use historical medians as descriptive benchmarks, not as guaranteed pricing guidance.
""")
    st.markdown("[Dataset source on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)")
