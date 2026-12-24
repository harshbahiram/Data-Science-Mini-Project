
# ============================================================
# NYC AIRBNB ANALYTICS DASHBOARD
# End-to-End Data Science Mini Project
# ============================================================

# 1. IMPORT LIBRARIES
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path


# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NYC Airbnb Analytics",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "analysis_ready_airbnb.csv"
)

# Airbnb-inspired color palette
COLORS = [
    "#FF5A5F",
    "#00A699",
    "#FCB045",
    "#636EFA",
    "#AB63FA"
]

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = COLORS

BOROUGH_COLORS = {
    "Manhattan": "#FF5A5F",
    "Brooklyn": "#00A699",
    "Queens": "#FCB045",
    "Bronx": "#636EFA",
    "Staten Island": "#AB63FA"
}

ROOM_COLORS = {
    "Entire home/apt": "#FF5A5F",
    "Private room": "#00A699",
    "Shared room": "#FCB045"
}

CORRELATION_COLUMNS = [
    "price",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365"
]


# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #1E2530;
        border: 1px solid #303846;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #FF5A5F;
        font-size: 28px;
        font-weight: 700;
    }

    [data-testid="stMetricLabel"] {
        color: #D1D5DB;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 10px 15px;
        border-radius: 8px;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1E2530;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# 4. LOAD DATASET
# ============================================================

@st.cache_data
def load_data(path, modified_time):

    data = pd.read_csv(
        path,
        parse_dates=["last_review"]
    )

    return data


if not DATA_PATH.exists():

    st.error(
        "Analysis-ready dataset not found. "
        "Run the data wrangling notebook first."
    )

    st.code(str(DATA_PATH))

    st.stop()


df = load_data(
    DATA_PATH,
    DATA_PATH.stat().st_mtime_ns
)

if df.empty:
    st.error("The dataset is empty.")
    st.stop()


# 5. DASHBOARD HEADER
# ============================================================

st.title("🏙️ NYC Airbnb Analytics Dashboard")

st.markdown(
    """
    Explore New York City's Airbnb accommodation market
    through interactive data visualizations, pricing analysis,
    geographical patterns, host characteristics and review trends.
    """
)

st.caption(
    "NYC Airbnb Open Data 2019 | "
    "End-to-End Data Science Mini Project"
)

st.divider()


# 6. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("🔎 Dashboard Filters")

st.sidebar.caption(
    "Customize the analysis using the filters below."
)

# Borough filter
borough_options = sorted(
    df["neighbourhood_group"].dropna().unique()
)

selected_boroughs = st.sidebar.multiselect(
    "Select Borough",
    options=borough_options,
    default=borough_options
)

# Dynamic neighbourhood filter
neighbourhood_options = sorted(
    df.loc[
        df["neighbourhood_group"].isin(selected_boroughs),
        "neighbourhood"
    ].dropna().unique()
)

selected_neighbourhoods = st.sidebar.multiselect(
    "Select Neighbourhood",
    options=neighbourhood_options,
    placeholder="All neighbourhoods"
)

# Room type filter
room_options = sorted(
    df["room_type"].dropna().unique()
)

selected_rooms = st.sidebar.multiselect(
    "Select Room Type",
    options=room_options,
    default=room_options
)

# Price range filter
min_price = int(df["price"].min())
max_price = int(df["price"].max())

selected_price = st.sidebar.slider(
    "Nightly Price Range (USD)",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price)
)

# Host type filter
host_options = sorted(
    df["host_type"].dropna().unique()
)

selected_hosts = st.sidebar.multiselect(
    "Select Host Type",
    options=host_options,
    default=host_options
)

# Availability filter
selected_availability = st.sidebar.slider(
    "Available Days per Year",
    min_value=0,
    max_value=365,
    value=(0, 365)
)

# Review status filter
review_options = sorted(
    df["review_status"].dropna().unique()
)

selected_review_status = st.sidebar.multiselect(
    "Review Status",
    options=review_options,
    default=review_options
)


# 7. APPLY FILTERS
# ============================================================

filtered_df = df[
    df["neighbourhood_group"].isin(selected_boroughs)
    &
    df["room_type"].isin(selected_rooms)
    &
    df["host_type"].isin(selected_hosts)
    &
    df["review_status"].isin(selected_review_status)
    &
    df["price"].between(
        selected_price[0],
        selected_price[1]
    )
    &
    df["availability_365"].between(
        selected_availability[0],
        selected_availability[1]
    )
].copy()

# Apply optional neighbourhood filter
if selected_neighbourhoods:

    filtered_df = filtered_df[
        filtered_df["neighbourhood"].isin(
            selected_neighbourhoods
        )
    ]

# Filter summary
st.sidebar.divider()

st.sidebar.metric(
    "Matching Listings",
    f"{len(filtered_df):,}"
)

matching_percentage = len(filtered_df) / len(df)

st.sidebar.progress(matching_percentage)

st.sidebar.caption(
    f"{matching_percentage * 100:.2f}% "
    "of total listings"
)

st.sidebar.divider()

st.sidebar.info(
    "This dashboard uses historical Airbnb data "
    "from 2019 and does not represent current "
    "market conditions."
)

# Handle empty results
if filtered_df.empty:

    st.warning(
        "No listings match the selected filters. "
        "Please adjust your filter selections."
    )

    st.stop()


# 8. KEY PERFORMANCE INDICATORS
# ============================================================

st.subheader("📊 Key Performance Indicators")

col1, col2, col3 = st.columns(3)
col4, col5, col6 = st.columns(3)

col1.metric(
    "Total Listings",
    f"{len(filtered_df):,}"
)

col2.metric(
    "Average Nightly Price",
    f"${filtered_df['price'].mean():,.2f}"
)

col3.metric(
    "Median Nightly Price",
    f"${filtered_df['price'].median():,.2f}"
)

col4.metric(
    "Unique Hosts",
    f"{filtered_df['host_id'].nunique():,}"
)

col5.metric(
    "Average Available Days",
    f"{filtered_df['availability_365'].mean():.1f}"
)

col6.metric(
    "Total Recorded Reviews",
    f"{filtered_df['number_of_reviews'].sum():,}"
)

st.divider()


# 9. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Market Overview",
    "💰 Pricing Analysis",
    "🗺️ Geographical Analysis",
    "👥 Host & Review Analysis",
    "📋 Data Explorer"
])


# ============================================================
# TAB 1: MARKET OVERVIEW
# ============================================================

with tab1:

    st.header("Market Overview")

    st.caption(
        "Understand the distribution of Airbnb listings "
        "across boroughs, neighbourhoods and room types."
    )

    col1, col2 = st.columns(2)

    # --------------------------------------------------------
    # Listings by borough
    # --------------------------------------------------------

    borough_counts = (
        filtered_df["neighbourhood_group"]
        .value_counts()
        .rename_axis("Borough")
        .reset_index(name="Listings")
    )

    fig = px.bar(
        borough_counts,
        x="Borough",
        y="Listings",
        color="Borough",
        color_discrete_map=BOROUGH_COLORS,
        text_auto=True,
        title="Listing Distribution by Borough"
    )

    fig.update_layout(
        showlegend=False,
        height=420
    )

    col1.plotly_chart(
        fig,
        use_container_width=True,
        key="borough_distribution"
    )

    # --------------------------------------------------------
    # Room type distribution
    # --------------------------------------------------------

    room_counts = (
        filtered_df["room_type"]
        .value_counts()
        .rename_axis("Room Type")
        .reset_index(name="Listings")
    )

    fig = px.pie(
        room_counts,
        names="Room Type",
        values="Listings",
        color="Room Type",
        color_discrete_map=ROOM_COLORS,
        hole=0.5,
        title="Room Type Distribution"
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent"
    )

    fig.update_layout(height=420)

    col2.plotly_chart(
        fig,
        use_container_width=True,
        key="room_distribution"
    )

    # --------------------------------------------------------
    # Top 10 neighbourhoods
    # --------------------------------------------------------

    top_neighbourhoods = (
        filtered_df.groupby(
            ["neighbourhood_group", "neighbourhood"]
        )
        .size()
        .reset_index(name="Listings")
        .nlargest(10, "Listings")
        .sort_values("Listings")
    )

    fig = px.bar(
        top_neighbourhoods,
        x="Listings",
        y="neighbourhood",
        color="neighbourhood_group",
        color_discrete_map=BOROUGH_COLORS,
        orientation="h",
        text_auto=True,
        title="Top 10 Neighbourhoods by Listing Count",
        labels={
            "neighbourhood": "Neighbourhood",
            "neighbourhood_group": "Borough"
        }
    )

    fig.update_layout(height=500)

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="top_neighbourhoods"
    )

    # --------------------------------------------------------
    # Room type composition across boroughs
    # --------------------------------------------------------

    room_composition = (
        filtered_df.groupby(
            ["neighbourhood_group", "room_type"]
        )
        .size()
        .reset_index(name="Listings")
    )

    fig = px.bar(
        room_composition,
        x="neighbourhood_group",
        y="Listings",
        color="room_type",
        color_discrete_map=ROOM_COLORS,
        barmode="stack",
        title="Room Type Composition Across Boroughs",
        labels={
            "neighbourhood_group": "Borough",
            "room_type": "Room Type"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="room_composition"
    )

    # --------------------------------------------------------
    # Borough summary table
    # --------------------------------------------------------

    st.subheader("Borough-wise Market Summary")

    borough_summary = filtered_df.groupby(
        "neighbourhood_group"
    ).agg(
        Listings=("id", "count"),
        Unique_Hosts=("host_id", "nunique"),
        Average_Price=("price", "mean"),
        Median_Price=("price", "median"),
        Average_Availability=("availability_365", "mean")
    ).round(2)

    borough_summary = borough_summary.sort_values(
        "Listings",
        ascending=False
    )

    st.dataframe(
        borough_summary,
        use_container_width=True
    )


# ============================================================
# TAB 2: PRICING ANALYSIS
# ============================================================

with tab2:

    st.header("Accommodation Pricing Analysis")

    st.caption(
        "Analyze nightly prices, price categories, "
        "minimum stay costs and geographical price differences."
    )

    col1, col2 = st.columns(2)

    # --------------------------------------------------------
    # Nightly price distribution
    # --------------------------------------------------------

    fig = px.histogram(
        filtered_df,
        x="price",
        nbins=80,
        title="Nightly Price Distribution",
        labels={
            "price": "Nightly Price (USD)"
        },
        color_discrete_sequence=["#FF5A5F"]
    )

    fig.add_vline(
        x=filtered_df["price"].median(),
        line_dash="dash",
        line_color="#00A699",
        annotation_text="Median"
    )

    fig.add_vline(
        x=filtered_df["price"].mean(),
        line_dash="dash",
        line_color="#FCB045",
        annotation_text="Mean"
    )

    fig.update_layout(
        yaxis_title="Number of Listings",
        height=420
    )

    col1.plotly_chart(
        fig,
        use_container_width=True,
        key="price_histogram"
    )

    # --------------------------------------------------------
    # Mean and median price by borough
    # --------------------------------------------------------

    borough_price = filtered_df.groupby(
        "neighbourhood_group"
    ).agg(
        Mean=("price", "mean"),
        Median=("price", "median")
    ).reset_index()

    fig = px.bar(
        borough_price,
        x="neighbourhood_group",
        y=["Mean", "Median"],
        barmode="group",
        title="Mean vs Median Price by Borough",
        labels={
            "neighbourhood_group": "Borough",
            "value": "Price (USD)",
            "variable": "Statistic"
        }
    )

    fig.update_layout(height=420)

    col2.plotly_chart(
        fig,
        use_container_width=True,
        key="mean_median_price"
    )

    # --------------------------------------------------------
    # Price distribution by room type
    # --------------------------------------------------------

    fig = px.box(
        filtered_df,
        x="room_type",
        y="price",
        color="room_type",
        color_discrete_map=ROOM_COLORS,
        log_y=True,
        title="Price Distribution by Room Type (Log Scale)",
        labels={
            "room_type": "Room Type",
            "price": "Nightly Price (USD)"
        }
    )

    fig.update_layout(
        showlegend=False,
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="room_price_boxplot"
    )

    # --------------------------------------------------------
    # Median price heatmap
    # --------------------------------------------------------

    price_matrix = pd.pivot_table(
        filtered_df,
        index="neighbourhood_group",
        columns="room_type",
        values="price",
        aggfunc="median"
    )

    fig = px.imshow(
        price_matrix,
        text_auto=".0f",
        aspect="auto",
        color_continuous_scale="RdYlGn_r",
        title="Median Price by Borough and Room Type",
        labels={
            "x": "Room Type",
            "y": "Borough",
            "color": "Price (USD)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="price_heatmap"
    )

    col1, col2 = st.columns(2)

    # --------------------------------------------------------
    # Price category distribution
    # --------------------------------------------------------

    price_categories = (
        filtered_df["price_category"]
        .value_counts()
        .rename_axis("Price Category")
        .reset_index(name="Listings")
    )

    fig = px.bar(
        price_categories,
        x="Price Category",
        y="Listings",
        color="Price Category",
        text_auto=True,
        title="Price Category Distribution",
        category_orders={
            "Price Category": [
                "Budget",
                "Affordable",
                "Mid-range",
                "Premium",
                "Luxury"
            ]
        }
    )

    fig.update_layout(showlegend=False)

    col1.plotly_chart(
        fig,
        use_container_width=True,
        key="price_categories"
    )

    # --------------------------------------------------------
    # Minimum stay categories
    # --------------------------------------------------------

    minimum_stay_summary = filtered_df.groupby(
        "minimum_stay_category"
    ).agg(
        Median_Price=("price", "median")
    ).reset_index()

    fig = px.bar(
        minimum_stay_summary,
        x="minimum_stay_category",
        y="Median_Price",
        color="minimum_stay_category",
        title="Median Price by Minimum Stay Category",
        labels={
            "minimum_stay_category": "Minimum Stay",
            "Median_Price": "Median Nightly Price (USD)"
        },
        category_orders={
            "minimum_stay_category": [
                "1-3 Nights",
                "4-7 Nights",
                "8-30 Nights",
                "Over 30 Nights"
            ]
        }
    )

    fig.update_layout(showlegend=False)

    col2.plotly_chart(
        fig,
        use_container_width=True,
        key="minimum_stay_price"
    )

    # --------------------------------------------------------
    # Estimated minimum stay cost
    # --------------------------------------------------------

    st.subheader("Estimated Minimum Stay Cost")

    stay_cost_summary = filtered_df.groupby(
        "room_type"
    ).agg(
        Median_Minimum_Nights=("minimum_nights", "median"),
        Median_Nightly_Price=("price", "median"),
        Median_Minimum_Stay_Cost=("minimum_stay_cost", "median")
    ).round(2)

    st.dataframe(
        stay_cost_summary,
        use_container_width=True
    )

    st.caption(
        "Estimated minimum stay cost excludes taxes, "
        "cleaning fees, service charges and discounts."
    )

    st.info(
        "Extreme prices are retained in the analysis. "
        "Median prices provide a more robust comparison "
        "when distributions are highly skewed. Price "
        "categories are project-defined classifications."
    )


# ============================================================
# TAB 3: GEOGRAPHICAL ANALYSIS
# ============================================================

with tab3:

    st.header("Geographical Distribution")

    st.caption(
        "Explore the approximate geographical concentration "
        "of Airbnb listings across New York City."
    )

    # --------------------------------------------------------
    # Aggregate geographical coordinates
    # --------------------------------------------------------

    map_data = filtered_df.assign(
        map_latitude=filtered_df["latitude"].round(2),
        map_longitude=filtered_df["longitude"].round(2)
    ).groupby(
        [
            "map_latitude",
            "map_longitude",
            "neighbourhood_group"
        ]
    ).agg(
        listings=("id", "count"),
        median_price=("price", "median")
    ).reset_index()

    # Suppress geographical cells with fewer than 5 listings
    map_data = map_data[
        map_data["listings"] >= 5
    ]

    # --------------------------------------------------------
    # Interactive geographical map
    # --------------------------------------------------------

    if map_data.empty:

        st.info(
            "Not enough matching listings to display "
            "aggregated geographical information."
        )

    else:

        fig = px.scatter_map(
            map_data,
            lat="map_latitude",
            lon="map_longitude",
            color="neighbourhood_group",
            color_discrete_map=BOROUGH_COLORS,
            size="listings",
            size_max=35,
            hover_data={
                "listings": True,
                "median_price": ":.2f",
                "map_latitude": False,
                "map_longitude": False
            },
            zoom=10,
            center={
                "lat": 40.7128,
                "lon": -73.98
            },
            map_style="carto-darkmatter",
            height=650,
            title="Airbnb Listing Concentration Across NYC",
            labels={
                "neighbourhood_group": "Borough",
                "listings": "Listings",
                "median_price": "Median Price (USD)"
            }
        )

        fig.update_layout(
            margin=dict(
                l=0,
                r=0,
                t=50,
                b=0
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="geographical_map"
        )

    st.caption(
        "Locations are aggregated into approximate geographical "
        "cells. Cells with fewer than five listings are suppressed "
        "to reduce location privacy risks."
    )

    # --------------------------------------------------------
    # Neighbourhood price analysis
    # --------------------------------------------------------

    neighbourhood_prices = filtered_df.groupby(
        ["neighbourhood_group", "neighbourhood"]
    ).agg(
        Median_Price=("price", "median"),
        Listings=("id", "count")
    ).reset_index()

    # Require at least 20 listings for price comparisons
    neighbourhood_prices = neighbourhood_prices[
        neighbourhood_prices["Listings"] >= 20
    ]

    col1, col2 = st.columns(2)

    # Most expensive neighbourhoods
    top_expensive = (
        neighbourhood_prices
        .nlargest(10, "Median_Price")
        .sort_values("Median_Price")
    )

    if not top_expensive.empty:

        fig = px.bar(
            top_expensive,
            x="Median_Price",
            y="neighbourhood",
            color="neighbourhood_group",
            color_discrete_map=BOROUGH_COLORS,
            orientation="h",
            title="Top 10 Neighbourhoods by Median Price",
            labels={
                "Median_Price": "Median Price (USD)",
                "neighbourhood": "Neighbourhood",
                "neighbourhood_group": "Borough"
            }
        )

        fig.update_layout(height=450)

        col1.plotly_chart(
            fig,
            use_container_width=True,
            key="expensive_neighbourhoods"
        )

    # Most affordable neighbourhoods
    top_affordable = (
        neighbourhood_prices
        .nsmallest(10, "Median_Price")
        .sort_values("Median_Price", ascending=False)
    )

    if not top_affordable.empty:

        fig = px.bar(
            top_affordable,
            x="Median_Price",
            y="neighbourhood",
            color="neighbourhood_group",
            color_discrete_map=BOROUGH_COLORS,
            orientation="h",
            title="10 Neighbourhoods with Lowest Median Price",
            labels={
                "Median_Price": "Median Price (USD)",
                "neighbourhood": "Neighbourhood",
                "neighbourhood_group": "Borough"
            }
        )

        fig.update_layout(height=450)

        col2.plotly_chart(
            fig,
            use_container_width=True,
            key="affordable_neighbourhoods"
        )

    if neighbourhood_prices.empty:

        st.info(
            "No neighbourhood contains at least "
            "20 matching listings."
        )

    st.caption(
        "Neighbourhood price comparisons require at least "
        "20 matching listings. Lower prices do not necessarily "
        "indicate better accommodation quality or value."
    )


# ============================================================
# TAB 4: HOST AND REVIEW ANALYSIS
# ============================================================

with tab4:

    st.header("Host and Review Analysis")

    st.caption(
        "Explore host characteristics, review patterns, "
        "availability and statistical relationships."
    )

    col1, col2 = st.columns(2)

    # --------------------------------------------------------
    # Host type distribution
    # --------------------------------------------------------

    host_distribution = (
        filtered_df["host_type"]
        .value_counts()
        .rename_axis("Host Type")
        .reset_index(name="Listings")
    )

    fig = px.pie(
        host_distribution,
        names="Host Type",
        values="Listings",
        hole=0.5,
        title="Listing Distribution by Host Type"
    )

    fig.update_traces(
        textinfo="percent+label"
    )

    col1.plotly_chart(
        fig,
        use_container_width=True,
        key="host_type_distribution"
    )

    # --------------------------------------------------------
    # Review status distribution
    # --------------------------------------------------------

    review_distribution = (
        filtered_df["review_status"]
        .value_counts()
        .rename_axis("Review Status")
        .reset_index(name="Listings")
    )

    fig = px.pie(
        review_distribution,
        names="Review Status",
        values="Listings",
        hole=0.5,
        title="Reviewed vs Unreviewed Listings"
    )

    fig.update_traces(
        textinfo="percent+label"
    )

    col2.plotly_chart(
        fig,
        use_container_width=True,
        key="review_status_distribution"
    )

    # --------------------------------------------------------
    # Price vs number of reviews
    # --------------------------------------------------------

    scatter_data = filtered_df.sample(
        n=min(5000, len(filtered_df)),
        random_state=42
    )

    fig = px.scatter(
        scatter_data,
        x="price",
        y="number_of_reviews",
        color="room_type",
        color_discrete_map=ROOM_COLORS,
        opacity=0.5,
        log_x=True,
        title="Nightly Price vs Number of Reviews",
        labels={
            "price": "Nightly Price (USD)",
            "number_of_reviews": "Number of Reviews",
            "room_type": "Room Type"
        }
    )

    fig.update_layout(height=500)

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="price_review_scatter"
    )

    st.caption(
        "Scatter plot displays up to 5,000 randomly "
        "sampled matching listings."
    )

    col1, col2 = st.columns(2)

    # --------------------------------------------------------
    # Availability distribution
    # --------------------------------------------------------

    fig = px.histogram(
        filtered_df,
        x="availability_365",
        nbins=40,
        title="Annual Availability Distribution",
        labels={
            "availability_365": "Available Days"
        },
        color_discrete_sequence=["#00A699"]
    )

    col1.plotly_chart(
        fig,
        use_container_width=True,
        key="availability_histogram"
    )

    # --------------------------------------------------------
    # Availability by room type
    # --------------------------------------------------------

    fig = px.box(
        filtered_df,
        x="room_type",
        y="availability_365",
        color="room_type",
        color_discrete_map=ROOM_COLORS,
        title="Availability Distribution by Room Type",
        labels={
            "room_type": "Room Type",
            "availability_365": "Available Days"
        }
    )

    fig.update_layout(showlegend=False)

    col2.plotly_chart(
        fig,
        use_container_width=True,
        key="availability_room_type"
    )

    # --------------------------------------------------------
    # Availability categories
    # --------------------------------------------------------

    availability_counts = (
        filtered_df["availability_category"]
        .value_counts()
        .rename_axis("Availability Category")
        .reset_index(name="Listings")
    )

    fig = px.bar(
        availability_counts,
        x="Availability Category",
        y="Listings",
        color="Availability Category",
        text_auto=True,
        title="Listing Distribution by Availability Category",
        category_orders={
            "Availability Category": [
                "Unavailable",
                "Low",
                "Moderate",
                "High",
                "Very High"
            ]
        }
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="availability_categories"
    )

    # --------------------------------------------------------
    # Host concentration analysis
    # --------------------------------------------------------

    st.subheader("Host Concentration Analysis")

    host_counts = (
        filtered_df.groupby("host_id")
        .size()
        .sort_values(ascending=False)
    )

    top_10_share = (
        host_counts.head(10).sum()
        / len(filtered_df) * 100
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Unique Hosts",
        f"{len(host_counts):,}"
    )

    col2.metric(
        "Average Listings per Host",
        f"{host_counts.mean():.2f}"
    )

    col3.metric(
        "Listing Share of Top 10 Hosts",
        f"{top_10_share:.2f}%"
    )

    # Anonymous host ranking
    top_hosts = host_counts.head(10).reset_index(
        name="Listings"
    )

    top_hosts["Host Rank"] = [
        f"Host {i + 1}"
        for i in range(len(top_hosts))
    ]

    fig = px.bar(
        top_hosts,
        x="Host Rank",
        y="Listings",
        text_auto=True,
        title="Top 10 Hosts by Number of Matching Listings",
        color_discrete_sequence=["#FF5A5F"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="host_concentration"
    )

    st.caption(
        "Host names and identifiers are excluded "
        "from the visualization."
    )

    # --------------------------------------------------------
    # Latest review year distribution
    # --------------------------------------------------------

    review_years = (
        filtered_df["last_review_year"]
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("Year")
        .reset_index(name="Listings")
    )

    if not review_years.empty:

        fig = px.bar(
            review_years,
            x="Year",
            y="Listings",
            title="Distribution of Latest Review Year",
            text_auto=True,
            color_discrete_sequence=["#00A699"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="latest_review_year"
        )

        st.caption(
            "This chart represents the year of each listing's "
            "latest recorded review, not total annual reviews "
            "or historical booking trends."
        )

    # --------------------------------------------------------
    # Correlation analysis
    # --------------------------------------------------------

    st.subheader("Correlation Analysis")

    correlation_method = st.radio(
        "Select Correlation Method",
        ["Pearson", "Spearman"],
        horizontal=True
    )

    if len(filtered_df) >= 2:

        correlation_matrix = filtered_df[
            CORRELATION_COLUMNS
        ].corr(
            method=correlation_method.lower()
        )

        fig = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=f"{correlation_method} Correlation Matrix"
        )

        fig.update_layout(height=550)

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="correlation_heatmap"
        )

        st.caption(
            "Blank cells indicate undefined correlations, "
            "which can occur when a variable is constant "
            "or contains insufficient observations."
        )

    else:

        st.warning(
            "At least two matching listings are "
            "required for correlation analysis."
        )

    st.info(
        "Correlation does not imply causation. "
        "Review counts do not directly measure bookings "
        "or customer satisfaction. Calendar availability "
        "does not measure actual occupancy."
    )


# ============================================================
# TAB 5: DATA EXPLORER
# ============================================================

with tab5:

    st.header("Interactive Data Explorer")

    st.write(
        f"Displaying {len(filtered_df):,} matching listings."
    )

    # --------------------------------------------------------
    # Select columns
    # --------------------------------------------------------

    display_columns = [
        "neighbourhood_group",
        "neighbourhood",
        "room_type",
        "price",
        "price_category",
        "minimum_nights",
        "minimum_stay_category",
        "minimum_stay_cost",
        "number_of_reviews",
        "reviews_per_month",
        "availability_365",
        "availability_percentage",
        "availability_category",
        "host_type",
        "review_status",
        "borough_median_price",
        "price_difference_percentage",
        "relative_price_category"
    ]

    selected_columns = st.multiselect(
        "Select Columns to Display",
        options=display_columns,
        default=[
            "neighbourhood_group",
            "neighbourhood",
            "room_type",
            "price",
            "price_category",
            "minimum_nights",
            "number_of_reviews",
            "availability_365",
            "host_type"
        ]
    )

    # --------------------------------------------------------
    # Interactive dataframe
    # --------------------------------------------------------

    if selected_columns:

        display_df = filtered_df[selected_columns].copy()

        st.dataframe(
            display_df,
            use_container_width=True,
            height=500,
            hide_index=True
        )

        # ----------------------------------------------------
        # Download filtered dataset
        # ----------------------------------------------------

        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Filtered Dataset",
            data=csv_data,
            file_name="filtered_airbnb_data.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Select at least one column to display."
        )

    st.caption(
        "Host names, host IDs, listing IDs and precise "
        "geographical coordinates are excluded from the "
        "data explorer and CSV download."
    )

    # --------------------------------------------------------
    # Descriptive statistics
    # --------------------------------------------------------

    st.subheader("Descriptive Statistics")

    descriptive_statistics = filtered_df[
        CORRELATION_COLUMNS
    ].describe().T.round(2)

    st.dataframe(
        descriptive_statistics,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Missing value summary
    # --------------------------------------------------------

    st.subheader("Missing Value Summary")

    missing_summary = pd.DataFrame({
        "Missing Count":
            filtered_df[display_columns].isna().sum(),

        "Missing Percentage":
            (
                filtered_df[display_columns]
                .isna().mean() * 100
            ).round(2)
    })

    missing_summary = missing_summary[
        missing_summary["Missing Count"] > 0
    ]

    if missing_summary.empty:

        st.success(
            "No missing values in the displayed "
            "analytical attributes."
        )

    else:

        st.dataframe(
            missing_summary,
            use_container_width=True
        )


# ============================================================
# 10. PROJECT INFORMATION AND ETHICAL CONSIDERATIONS
# ============================================================

st.divider()

with st.expander("ℹ️ About This Dashboard"):

    st.markdown(
        """
        ### Project Information

        **Project Title:**
        NYC Airbnb – Accommodation Pricing and
        Rental Market Analysis

        **Project Type:**
        End-to-End Data Science Mini Project

        **Dataset:**
        NYC Airbnb Open Data (2019)

        **Source:**
        [Kaggle Dataset](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)

        ### Project Objectives

        - Understand Airbnb accommodation pricing.
        - Analyze geographical listing distribution.
        - Compare accommodation types.
        - Examine host characteristics.
        - Investigate review and availability patterns.
        - Present findings through interactive visualizations.

        ### Data Science Lifecycle

        1. Problem Definition
        2. Data Acquisition
        3. Data Understanding
        4. Data Quality Assessment
        5. Data Cleaning
        6. Data Wrangling and Feature Engineering
        7. Statistical Analysis
        8. Exploratory Data Analysis
        9. Interactive Dashboard
        10. Interpretation and Recommendations

        ### Ethical Considerations

        - Host names and identifiers are not displayed.
        - Precise listing coordinates are not displayed.
        - Geographical locations are aggregated.
        - Small geographical groups are suppressed.
        - These measures reduce privacy risks but do not
          guarantee complete anonymization.
        - Findings are intended for educational purposes.
        - Analysis should not be used to discriminate
          against hosts or neighbourhoods.

        ### Limitations

        - The dataset represents historical conditions
          from 2019.
        - Listed prices may differ from actual booking prices.
        - Taxes, cleaning fees and service fees are unavailable.
        - Calendar availability does not represent occupancy.
        - Review counts do not directly represent bookings
          or customer satisfaction.
        - Statistical associations do not establish causation.
        - Multiple listings may belong to the same host.
        - Property amenities and accommodation quality
          are not fully represented.
        - Findings cannot be directly generalized to
          the current Airbnb market.

        ### Technologies Used

        - Python
        - Pandas
        - NumPy
        - SciPy
        - Matplotlib
        - Seaborn
        - Plotly
        - Streamlit
        - Jupyter Notebook
        - Git and GitHub
        - Visual Studio Code
        """
    )


# ============================================================
# 11. DASHBOARD FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #9CA3AF;
        padding: 15px;
    ">
        <h4>NYC Airbnb Analytics Dashboard</h4>
        <p>End-to-End Data Science Mini Project</p>
        <p>Built using Python, Streamlit and Plotly</p>
        <p>Dataset: NYC Airbnb Open Data 2019</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# END OF DASHBOARD
# ============================================================
