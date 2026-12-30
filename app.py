"""
app.py - ReclaimAI: Multimodal Lost & Found Object Matching System
------------------------------------------------------------------
Summary:
An interactive, 100% open-source AI Lost & Found Object Matching System built with
Streamlit, scikit-learn, Pillow, Pandas, and Plotly. It fuses TF-IDF semantic text
similarity, 114-dim HSV spatial visual embeddings, and Haversine geospatial/temporal
scoring to automatically pair Lost and Found reports, verify claims side-by-side,
and support instant photo + description search.
"""

import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

from matching_engine import MultimodalLostFoundMatcher

st.set_page_config(
    page_title="ReclaimAI | Lost & Found Object Matcher",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_matcher():
    return MultimodalLostFoundMatcher(csv_path="data/lost_found_items.csv")


def render_image_card(image_path: str, caption: str = "", width: int = 180):
    if image_path and os.path.exists(str(image_path)):
        st.image(str(image_path), caption=caption, width=width)
    else:
        st.info("No image attached")


def main():
    matcher = get_matcher()
    df = matcher.df

    # Sidebar: Fusion Weights & System Overview
    with st.sidebar:
        st.title("🔍 ReclaimAI")
        st.caption("Multimodal Lost & Found Object Matching Engine")
        st.divider()

        st.subheader("AI Similarity Weights")
        w_text = st.slider("Text Semantics Weight", 0.0, 1.0, 0.45, 0.05)
        w_vis = st.slider("Visual Image Weight", 0.0, 1.0, 0.35, 0.05)
        w_ctx = st.slider("Location / Category / Date Weight", 0.0, 1.0, 0.20, 0.05)

        total_w = (w_text + w_vis + w_ctx) or 1.0
        norm_weights = (w_text / total_w, w_vis / total_w, w_ctx / total_w)

        st.divider()
        lost_count = int((df["status"] == "Lost").sum())
        found_count = int((df["status"] == "Found").sum())
        c1, c2 = st.columns(2)
        c1.metric("Lost Reports", lost_count)
        c2.metric("Found Items", found_count)
        st.metric("Total Indexed Items", len(df))

    # Main Header
    st.title("AI-Based Lost & Found Object Matching System")
    st.markdown(
        "Automatically match **Lost** and **Found** reports by combining **NLP text embeddings**, "
        "**spatial HSV visual descriptors**, and **geospatial/temporal proximity**."
    )

    tab_match, tab_search, tab_report, tab_inventory = st.tabs([
        "🎯 Automated AI Pair Matcher",
        "🔎 Instant Text & Photo Search",
        "➕ Report Lost / Found Item",
        "📋 Full Inventory & Analytics",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Automated AI Pair Matcher (Lost <-> Found Side-by-Side Verification)
    # -------------------------------------------------------------------------
    with tab_match:
        col_sel1, col_sel2 = st.columns([1, 2], gap="large")

        with col_sel1:
            direction = st.radio(
                "Match Direction",
                ["Match a Lost Item → Found Pool", "Match a Found Item → Lost Pool"],
            )
            source_status = "Lost" if "Lost Item →" in direction else "Found"
            source_df = df[df["status"] == source_status]

            item_options = {
                f"{r['item_id']} | {r['title']} ({r['color']})": r["item_id"]
                for _, r in source_df.iterrows()
            }
            selected_label = st.selectbox(f"Select {source_status} Item", options=list(item_options.keys()))
            selected_id = item_options[selected_label]
            q_row = df[df["item_id"] == selected_id].iloc[0]

            st.markdown("**Selected Query Item**")
            render_image_card(q_row["image_path"], caption=f"{q_row['item_id']} • {q_row['category']}", width=210)
            st.write(f"**Title:** {q_row['title']}")
            st.write(f"**Color / Brand:** {q_row['color']} • {q_row.get('brand', 'N/A')}")
            st.write(f"**Location:** {q_row['location']}")
            st.write(f"**Date Reported:** {q_row['date_reported']}")
            st.caption(q_row["description"])

        with col_sel2:
            st.subheader("Top Ranked Candidate Matches")
            matches_df = matcher.find_matches_for_item(selected_id, weights=norm_weights, top_k=5)

            if matches_df.empty:
                st.warning("No opposite-status items available to compare.")
            else:
                # Top match highlight banner
                best = matches_df.iloc[0]
                badge = "High Confidence Match" if best["hybrid_score"] >= 70 else "Moderate Candidate Match"
                st.success(
                    f"**Top Match ({badge}):** `{best['match_item_id']}` — **{best['title']}** "
                    f"(**{best['hybrid_score']:.1f}%** overall similarity • {best['distance_m']} m apart)"
                )

                # Side-by-side comparison cards for top 3 matches
                for rank, m in matches_df.head(3).iterrows():
                    with st.container(border=True):
                        c_img, c_info, c_scores = st.columns([1, 2.2, 1.3])
                        with c_img:
                            render_image_card(m["image_path"], caption=f"Rank #{rank + 1}: {m['match_item_id']}", width=140)
                        with c_info:
                            st.markdown(f"#### #{rank + 1} • {m['title']}")
                            st.write(f"**Category:** {m['category']} | **Color:** {m['color']} | **Brand:** {m['brand']}")
                            st.write(f"**Location:** {m['location']} (*{m['distance_m']} m away*)")
                            st.write(f"**Reported:** {m['date_reported']} | **Contact:** {m['contact_name']} (`{m['contact_email']}`)")
                            st.caption(m["description"])
                        with c_scores:
                            st.metric("Hybrid Score", f"{m['hybrid_score']:.1f}%")
                            st.write(f"📝 Text: **{m['text_score']:.1f}%**")
                            st.write(f"🖼️ Visual: **{m['visual_score']:.1f}%**")
                            st.write(f"📍 Context: **{m['context_score']:.1f}%**")

                # Score breakdown grouped bar chart
                fig_breakdown = go.Figure()
                for col_name, label, color in [
                    ("text_score", "Text Similarity", "#2563EB"),
                    ("visual_score", "Visual Similarity", "#059669"),
                    ("context_score", "Context & Geo", "#D97706"),
                ]:
                    fig_breakdown.add_trace(
                        go.Bar(name=label, x=matches_df["match_item_id"], y=matches_df[col_name], marker_color=color)
                    )
                fig_breakdown.update_layout(
                    barmode="group",
                    title="Modality Score Breakdown Across Top Candidates",
                    yaxis=dict(range=[0, 105], title="Similarity (%)"),
                    height=310,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig_breakdown, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 2: Instant Text & Photo Search
    # -------------------------------------------------------------------------
    with tab_search:
        st.subheader("Search Inventory with Free-Text Description and/or Reference Photo")
        sc1, sc2 = st.columns([1.2, 1], gap="large")
        with sc1:
            search_pool = st.radio("Search Within", ["Found", "Lost"], horizontal=True)
            free_text = st.text_input(
                "Describe the object (color, brand, type, location clues)",
                placeholder="e.g., navy blue laptop backpack with light blue pocket near library",
            )
            uploaded_query_img = st.file_uploader(
                "Optional: Upload an image of the item (JPG/PNG)",
                type=["jpg", "jpeg", "png"],
            )
        with sc2:
            pil_query_img = None
            if uploaded_query_img is not None:
                pil_query_img = Image.open(uploaded_query_img)
                st.image(pil_query_img, caption="Uploaded Query Photo", width=190)

        if st.button("🔍 Run Multimodal Search", type="primary"):
            if not free_text.strip() and pil_query_img is None:
                st.warning("Enter a text description or upload an image to search.")
            else:
                hits = matcher.search_by_ad_hoc_query(
                    query_text=free_text,
                    target_status=search_pool,
                    query_image=pil_query_img,
                    top_k=5,
                )
                if hits.empty:
                    st.info("No matching items found.")
                else:
                    for _, h in hits.iterrows():
                        with st.container(border=True):
                            hc1, hc2, hc3 = st.columns([1, 2.5, 1])
                            with hc1:
                                render_image_card(h["image_path"], caption=h["item_id"], width=120)
                            with hc2:
                                st.markdown(f"**{h['title']}** ({h['category']} • {h['color']})")
                                st.write(f"📍 {h['location']} | 📅 {h['date_reported']}")
                                st.caption(h["description"])
                            with hc3:
                                st.metric("Match Score", f"{h['match_score']:.1f}%")
                                st.caption(f"Text: {h['text_score']:.0f}% | Visual: {h['visual_score']:.0f}%")

    # -------------------------------------------------------------------------
    # TAB 3: Report a New Lost or Found Item
    # -------------------------------------------------------------------------
    with tab_report:
        st.subheader("Submit a New Lost or Found Report")
        st.markdown("New submissions are immediately saved to `data/lost_found_items.csv` and indexed for matching.")

        with st.form("report_item_form", clear_on_submit=True):
            r1, r2, r3 = st.columns(3)
            new_status = r1.selectbox("Report Type", ["Lost", "Found"])
            new_category = r2.selectbox(
                "Category",
                [
                    "Bags & Backpacks",
                    "Electronics",
                    "Bottles & Drinkware",
                    "Wallets & IDs",
                    "Keys & Access Cards",
                    "Accessories & Jewelry",
                    "Personal Gear",
                ],
            )
            new_color = r3.text_input("Primary Color", placeholder="e.g., Navy Blue, Black, Red")

            r4, r5 = st.columns(2)
            new_title = r4.text_input("Item Title", placeholder="e.g., Black Wireless Earbuds Case")
            new_brand = r5.text_input("Brand / Model (Optional)", placeholder="e.g., Sony, Apple, HydroPeak")

            new_desc = st.text_area(
                "Detailed Description (distinguishing marks, stickers, contents)",
                height=90,
            )

            r6, r7, r8 = st.columns(3)
            new_loc = r6.text_input("Location Lost/Found", placeholder="e.g., Central Library 1st Floor")
            new_lat = r7.number_input("Latitude", value=13.0105, format="%.4f")
            new_lon = r8.number_input("Longitude", value=80.2358, format="%.4f")

            r9, r10, r11 = st.columns(3)
            new_date = r9.date_input("Date Reported")
            new_name = r10.text_input("Contact Name", placeholder="Your Name")
            new_email = r11.text_input("Contact Email", placeholder="name@example.org")

            new_photo = st.file_uploader("Upload Item Photo (Optional, JPG/PNG)", type=["jpg", "jpeg", "png"])

            if st.form_submit_button("💾 Submit & Index Item"):
                if not new_title.strip() or not new_desc.strip() or not new_loc.strip():
                    st.error("Title, Description, and Location are required.")
                else:
                    pil_photo = Image.open(new_photo) if new_photo is not None else None
                    created_id = matcher.add_item(
                        {
                            "status": new_status,
                            "title": new_title.strip(),
                            "category": new_category,
                            "color": new_color.strip() or "Unspecified",
                            "brand": new_brand.strip() or "Generic",
                            "description": new_desc.strip(),
                            "location": new_loc.strip(),
                            "lat": float(new_lat),
                            "lon": float(new_lon),
                            "date_reported": str(new_date),
                            "contact_name": new_name.strip() or "Anonymous",
                            "contact_email": new_email.strip() or "helpdesk@example.org",
                        },
                        uploaded_image=pil_photo,
                    )
                    st.success(f"Item **{created_id}** has been registered and indexed! Switch to Tab 1 to view AI matches.")

    # -------------------------------------------------------------------------
    # TAB 4: Full Inventory & Analytics
    # -------------------------------------------------------------------------
    with tab_inventory:
        st.subheader("Registered Lost & Found Database")
        status_filter = st.multiselect("Filter by Status", ["Lost", "Found"], default=["Lost", "Found"])
        filtered_df = df[df["status"].isin(status_filter)]

        cols_to_show = [
            "item_id", "status", "title", "category", "color", "brand",
            "location", "date_reported", "contact_name",
        ]
        st.dataframe(filtered_df[cols_to_show], use_container_width=True, hide_index=True)

        cat_summary = df.groupby(["category", "status"]).size().reset_index(name="count")
        fig_inv = px.bar(
            cat_summary,
            x="category",
            y="count",
            color="status",
            barmode="group",
            title="Lost vs. Found Distribution by Object Category",
            color_discrete_map={"Lost": "#DC2626", "Found": "#059669"},
        )
        fig_inv.update_layout(height=340)
        st.plotly_chart(fig_inv, use_container_width=True)


if __name__ == "__main__":
    main()
