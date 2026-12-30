"""
app.py - SpotGuard AI: Campus Lost-Item Hotspot Predictor
----------------------------------------------------------
Summary:
An interactive, 100% open-source Spatiotemporal AI Hotspot Prediction System built
with Streamlit, scikit-learn, Pandas, NumPy, and Plotly. It forecasts high-risk
lost-item zones across campus by time shift, day of week, weather, and exam/event
schedules, visualizes spatial hotspot density maps, identifies top at-risk item
categories, and generates actionable patrol & prevention plans.
"""

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from predictor_engine import CampusHotspotPredictor

st.set_page_config(
    page_title="SpotGuard AI | Campus Lost-Item Hotspot Predictor",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_predictor():
    return CampusHotspotPredictor(data_dir="data")


def main():
    predictor = get_predictor()
    inc_df = predictor.incidents_df

    # Sidebar: Scenario Controls & Model Performance
    with st.sidebar:
        st.title("📍 SpotGuard AI")
        st.caption("Spatiotemporal Lost-Item Hotspot Predictor")
        st.divider()

        st.subheader("Forecast Scenario Parameters")
        sel_day = st.selectbox(
            "Day of Week",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            index=2,
        )
        sel_shift = st.selectbox(
            "Time Shift",
            ["Morning (07-10)", "Midday (11-14)", "Afternoon (15-18)", "Evening (19-22)"],
            index=1,
        )
        sel_weather = st.selectbox("Weather Condition", ["Clear", "Cloudy", "Rainy"], index=0)
        is_exam = st.toggle("Exam / Finals Week Surge", value=False)
        is_event = st.toggle("Major Campus Event / Fest", value=False)

        st.divider()
        st.markdown("**Historical Dataset & Model Diagnostics**")
        c1, c2 = st.columns(2)
        c1.metric("Logged Incidents", f"{predictor.metrics['total_incidents']:,}")
        c2.metric("Recovery Rate", f"{predictor.metrics['recovery_rate']}%")
        st.caption(
            f"Shift Regressor MAE: `{predictor.metrics['mae']}` | "
            f"Category Classifier Acc: `{predictor.metrics['cat_acc']}%`"
        )

    # Main Title
    st.title("AI-Based Campus Lost-Item Hotspot Predictor")
    st.markdown(
        "Predict where and when items are most likely to be misplaced across campus zones "
        "to optimize **preventive signage**, **security sweeps**, and **recovery desk staffing**."
    )

    # Compute live scenario predictions
    forecast_df = predictor.predict_zone_hotspots(
        day_of_week=sel_day,
        shift=sel_shift,
        weather=sel_weather,
        is_exam_week=is_exam,
        is_event_day=is_event,
    )

    # Top KPI Summary Strip
    top_zone = forecast_df.iloc[0]
    critical_count = int((forecast_df["risk_tier"] == "Critical Hotspot").sum())
    avg_risk = float(forecast_df["risk_score"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("#1 Predicted Hotspot", top_zone["zone_name"].split("&")[0].strip(), f"Risk: {top_zone['risk_score']}/100")
    k2.metric("Critical Zones Active", f"{critical_count} / {len(forecast_df)}")
    k3.metric("Campus-Wide Risk Index", f"{avg_risk:.1f} / 100")
    k4.metric("Top At-Risk Item Type", top_zone["top_item_risk"], f"{top_zone['category_prob']}% likelihood")

    tab_forecast, tab_heatmap, tab_trends, tab_logs = st.tabs([
        "🎯 Live Hotspot Map & Patrol Plan",
        "🕒 Spatiotemporal Heatmap",
        "📈 Historical Trends & Recovery",
        "🗂️ Incident Dataset Explorer",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Live Spatial Hotspot Map & Ranked Action Plan
    # -------------------------------------------------------------------------
    with tab_forecast:
        col_map, col_rank = st.columns([1.25, 1.15], gap="large")

        with col_map:
            st.subheader("Campus Spatial Risk Map")
            fig_map = px.scatter_mapbox(
                forecast_df,
                lat="lat",
                lon="lon",
                size="risk_score",
                color="risk_score",
                hover_name="zone_name",
                hover_data={
                    "zone_type": True,
                    "risk_score": True,
                    "expected_incidents": True,
                    "top_item_risk": True,
                    "lat": False,
                    "lon": False,
                },
                color_continuous_scale="YlOrRd",
                range_color=[10, 95],
                size_max=34,
                zoom=14.6,
                mapbox_style="carto-positron",
            )
            fig_map.update_layout(height=440, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_map, use_container_width=True)

        with col_rank:
            st.subheader("Zone Risk Ranking & Dispatch Recommendations")
            for idx, row in forecast_df.iterrows():
                tier = row["risk_tier"]
                badge = "🔴" if tier == "Critical Hotspot" else ("🟠" if tier == "Elevated Risk" else "🟢")
                with st.container(border=True):
                    r_left, r_right = st.columns([2.4, 1])
                    with r_left:
                        st.markdown(f"**#{idx + 1} {badge} {row['zone_name']}** (`{row['zone_type']}`)")
                        st.caption(
                            f"Likely Lost Item: **{row['top_item_risk']}** ({row['category_prob']}%) • "
                            f"Action: *{row['recommended_action']}*"
                        )
                    with r_right:
                        st.metric("Risk Score", f"{row['risk_score']:.0f}/100")

    # -------------------------------------------------------------------------
    # TAB 2: Spatiotemporal Zone x Hour Heatmap
    # -------------------------------------------------------------------------
    with tab_heatmap:
        st.subheader("Historical Incident Density by Campus Zone & Hour of Day")
        st.markdown("Identifies recurring daily bottleneck windows where misplaced items peak.")

        pivot = (
            inc_df.pivot_table(
                index="zone_name",
                columns="hour",
                values="incident_id",
                aggfunc="count",
                fill_value=0,
            )
            .sort_index()
        )
        fig_hm = px.imshow(
            pivot,
            labels=dict(x="Hour of Day (24h)", y="Campus Zone", color="Incidents"),
            color_continuous_scale="Blues",
            text_auto=True,
            aspect="auto",
        )
        fig_hm.update_layout(height=460, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_hm, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 3: Historical Trends, Weather Impact & Recovery Rates
    # -------------------------------------------------------------------------
    with tab_trends:
        t1, t2 = st.columns(2, gap="large")
        with t1:
            cat_stats = (
                inc_df.groupby("item_category")
                .agg(total=("incident_id", "count"), recovery_pct=("recovered", lambda s: round(s.mean() * 100, 1)))
                .reset_index()
                .sort_values("total", ascending=True)
            )
            fig_cat = px.bar(
                cat_stats,
                x="total",
                y="item_category",
                orientation="h",
                color="recovery_pct",
                color_continuous_scale="Tealgrn",
                labels={"total": "Reported Lost Items", "item_category": "Category", "recovery_pct": "Recovery %"},
                title="Lost Items & Recovery Rate by Category",
            )
            fig_cat.update_layout(height=380)
            st.plotly_chart(fig_cat, use_container_width=True)

        with t2:
            inc_df_m = inc_df.copy()
            inc_df_m["month"] = pd.to_datetime(inc_df_m["date"]).dt.to_period("M").astype(str)
            monthly = inc_df_m.groupby(["month", "weather"]).size().reset_index(name="incidents")
            fig_m = px.bar(
                monthly,
                x="month",
                y="incidents",
                color="weather",
                title="Monthly Lost-Item Volume by Weather Condition",
                color_discrete_map={"Clear": "#3B82F6", "Cloudy": "#94A3B8", "Rainy": "#0F766E"},
            )
            fig_m.update_layout(height=380)
            st.plotly_chart(fig_m, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 4: Historical Incident Log Explorer
    # -------------------------------------------------------------------------
    with tab_logs:
        st.subheader("Campus Lost-Item Incident Logs")
        sel_zones = st.multiselect(
            "Filter by Campus Zone",
            options=sorted(inc_df["zone_name"].unique()),
            default=sorted(inc_df["zone_name"].unique())[:3],
        )
        view_df = inc_df[inc_df["zone_name"].isin(sel_zones)] if sel_zones else inc_df
        st.dataframe(view_df.head(250), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
