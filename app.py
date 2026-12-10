from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).parent

st.set_page_config(
    page_title="Movie Sentiment & Topics",
    page_icon="🎬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: #f5f7fb;
        border: 1px solid #e8ebf2;
        padding: 1rem 1.15rem;
        border-radius: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_snapshot(filename: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / filename)


sentiment_models = load_snapshot("sentiment_models.csv")
topic_models = load_snapshot("topic_models.csv")
topic_profiles = load_snapshot("topic_profiles.csv")

st.title("🎬 Movie Review Sentiment & Topic Dashboard")
st.caption(
    "Presentation view of the saved analysis in Sentiment_analysis_Project.ipynb"
    " · 1,000 IMDb movie descriptions · five transformer comparisons"
)

with st.sidebar:
    st.header("Dashboard guide")
    st.write("Explore the saved sentiment and topic-model results using the tabs.")
    st.divider()
    st.markdown(
        "**Document-level drill-down**\n\n"
        "Upload `Master_Movie_NLP_Analysis.csv`, exported by the notebook's final cell, "
        "to explore individual movies."
    )
    master_upload = st.file_uploader(
        "Upload the master analysis CSV",
        type=["csv"],
        help="This is the merged output containing movie metadata, sentiment, and topic labels.",
    )
    st.caption("This dashboard displays saved results; it does not rerun transformer models.")

tabs = st.tabs(["Overview", "Sentiment models", "Topic discovery", "Movie explorer"])

with tabs[0]:
    st.subheader("Executive summary")
    metrics = st.columns(4)
    metrics[0].metric("Movies analyzed", "1,000")
    metrics[1].metric("Text passages", "998")
    metrics[2].metric("BERTopic groups", "68")
    metrics[3].metric("Rating ↔ sentiment", "r = 0.093", help="Pearson correlation reported by the notebook.")

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("#### RoBERTa dominant sentiment")
        distribution = pd.DataFrame(
            {
                "Sentiment": ["Neutral", "Negative", "Positive"],
                "Movies": [677, 276, 47],
            }
        )
        fig = px.pie(
            distribution,
            names="Sentiment",
            values="Movies",
            hole=0.62,
            color="Sentiment",
            color_discrete_map={
                "Positive": "#36a37c",
                "Neutral": "#8290a8",
                "Negative": "#e16b6b",
            },
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("#### Topic groups with the strongest sentiment")
        topic_view = topic_profiles[topic_profiles["Topic"] != -1].copy()
        topic_view["Sentiment Score"] = pd.to_numeric(topic_view["Sentiment Score"])
        topic_view = topic_view.sort_values("Sentiment Score")
        extremes = pd.concat([topic_view.head(5), topic_view.tail(5)])
        fig = px.bar(
            extremes,
            x="Sentiment Score",
            y="Topic Label",
            color="Sentiment Score",
            color_continuous_scale=["#d96868", "#e7eaf0", "#35a37b"],
            color_continuous_midpoint=0,
            hover_data={"Row Count": True, "Sentiment Score": ":.3f"},
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            xaxis_title="Average net sentiment score",
            yaxis_title="",
            coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10),
        )
        st.plotly_chart(fig, width="stretch")

    st.info(
        "Neutral sentiment was the largest class (677 of 1,000 movies). "
        "The weak rating correlation (Pearson r = 0.093) suggests the model sentiment "
        "score and numeric movie rating capture different signals."
    )
    st.caption(
        "The notebook reports 998 valid passages for topic modeling; its sentiment "
        "summary classifies 1,000 movie descriptions."
    )

with tabs[1]:
    st.subheader("How the transformer sentiment models compare")
    st.write(
        "Average class probabilities and net sentiment scores from the notebook's "
        "five-model comparison. Scores above zero lean positive; scores below zero lean negative."
    )

    sentiment_long = sentiment_models.melt(
        id_vars="Model",
        value_vars=["Positive (%)", "Neutral (%)", "Negative (%)"],
        var_name="Class",
        value_name="Average probability (%)",
    )
    sentiment_long["Average probability (%)"] = pd.to_numeric(
        sentiment_long["Average probability (%)"], errors="coerce"
    )
    fig = px.bar(
        sentiment_long,
        x="Model",
        y="Average probability (%)",
        color="Class",
        barmode="group",
        color_discrete_map={
            "Positive (%)": "#36a37c",
            "Neutral (%)": "#8290a8",
            "Negative (%)": "#e16b6b",
        },
        hover_data={"Average probability (%)": ":.2f"},
    )
    fig.update_layout(legend_title="", yaxis_title="Average probability (%)")
    st.plotly_chart(fig, width="stretch")

    score_chart = sentiment_models.copy()
    score_chart["Net Sentiment Score"] = pd.to_numeric(score_chart["Net Sentiment Score"])
    score_chart = score_chart.sort_values("Net Sentiment Score")
    fig = px.bar(
        score_chart,
        x="Net Sentiment Score",
        y="Model",
        orientation="h",
        color="Net Sentiment Score",
        color_continuous_scale=["#d96868", "#e7eaf0", "#35a37b"],
        color_continuous_midpoint=0,
        hover_data={"Net Sentiment Score": ":.4f"},
    )
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Net sentiment score")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sentiment_models, hide_index=True, width="stretch")
    st.caption(
        "The notebook output records a missing neutral probability for DistilBERT; "
        "it is shown as missing rather than interpreted as zero."
    )

with tabs[2]:
    st.subheader("Topic discovery across embedding models")
    st.write(
        "BERTopic was run with five transformer embedding models. The comparison below "
        "shows topic coherence, diversity, review coverage, and outlier rates."
    )
    topic_metric = st.selectbox(
        "Compare models by",
        ["C_v Coherence", "Topic Diversity", "Row Coverage (%)", "Outliers (%)"],
    )
    topic_model_view = topic_models.copy()
    topic_model_view[topic_metric] = pd.to_numeric(topic_model_view[topic_metric])
    fig = px.bar(
        topic_model_view.sort_values(topic_metric, ascending=topic_metric == "Outliers (%)"),
        x=topic_metric,
        y="Transformer",
        orientation="h",
        color=topic_metric,
        color_continuous_scale="Blues",
        text=topic_metric,
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title=topic_metric)
    st.plotly_chart(fig, width="stretch")
    with st.expander("Full embedding-model comparison"):
        st.dataframe(topic_models, hide_index=True, width="stretch")

    st.markdown("#### Explore the RoBERTa topic profiles")
    include_outliers = st.checkbox("Include unclassified outliers", value=False)
    profiles = topic_profiles.copy()
    if not include_outliers:
        profiles = profiles[profiles["Topic"] != -1]
    query = st.text_input("Search topic labels", placeholder="e.g. space, family, detective")
    if query:
        profiles = profiles[profiles["Topic Label"].str.contains(query, case=False, na=False)]
    profiles["Row Count"] = pd.to_numeric(profiles["Row Count"])
    profiles["Sentiment Score"] = pd.to_numeric(profiles["Sentiment Score"])
    profiles = profiles.sort_values("Row Count", ascending=False)
    st.dataframe(
        profiles,
        hide_index=True,
        width="stretch",
        column_config={
            "Sentiment Score": st.column_config.NumberColumn(format="%.3f"),
            "Positive (%)": st.column_config.NumberColumn(format="%.2f"),
            "Negative (%)": st.column_config.NumberColumn(format="%.2f"),
            "Rating": st.column_config.NumberColumn(format="%.2f"),
        },
    )

with tabs[3]:
    st.subheader("Explore individual movies")
    if master_upload is None:
        st.info(
            "Upload `Master_Movie_NLP_Analysis.csv` from the final notebook cell to "
            "filter and inspect the full movie-level results. The summary tabs are "
            "available without this file."
        )
    else:
        movies = pd.read_csv(master_upload)
        required = {"Document", "Sentiment Score", "Dominant Sentiment"}
        missing = sorted(required - set(movies.columns))
        if missing:
            st.error(
                "This file is missing required master-export columns: "
                + ", ".join(missing)
            )
        else:
            filtered = movies.copy()
            if "Genre" in filtered.columns:
                genres = sorted(
                    genre.strip()
                    for cell in filtered["Genre"].dropna().astype(str)
                    for genre in cell.split(",")
                    if genre.strip()
                )
                selected_genres = st.multiselect("Genre", sorted(set(genres)))
                if selected_genres:
                    filtered = filtered[
                        filtered["Genre"].fillna("").astype(str).map(
                            lambda value: any(
                                genre.casefold()
                                in {item.strip().casefold() for item in value.split(",")}
                                for genre in selected_genres
                            )
                        )
                    ]
            sentiments = sorted(filtered["Dominant Sentiment"].dropna().astype(str).unique())
            selected_sentiments = st.multiselect("Sentiment", sentiments)
            if selected_sentiments:
                filtered = filtered[
                    filtered["Dominant Sentiment"].astype(str).isin(selected_sentiments)
                ]
            if "Topic Label" in filtered.columns:
                labels = sorted(filtered["Topic Label"].dropna().astype(str).unique())
                selected_topics = st.multiselect("Topic", labels)
                if selected_topics:
                    filtered = filtered[filtered["Topic Label"].astype(str).isin(selected_topics)]

            title_column = "Title" if "Title" in filtered.columns else "Document"
            search = st.text_input("Search titles or document IDs")
            if search:
                filtered = filtered[
                    filtered[title_column].astype(str).str.contains(search, case=False, na=False)
                ]

            st.metric("Movies in current view", f"{len(filtered):,}")
            if "Rating" in filtered.columns:
                filtered["Rating"] = pd.to_numeric(filtered["Rating"], errors="coerce")
                chart = px.scatter(
                    filtered,
                    x="Rating",
                    y="Sentiment Score",
                    color="Dominant Sentiment",
                    hover_name=title_column,
                    hover_data=["Topic Label"] if "Topic Label" in filtered.columns else None,
                    color_discrete_map={
                        "Positive": "#36a37c",
                        "Neutral": "#8290a8",
                        "Negative": "#e16b6b",
                    },
                )
                chart.update_layout(yaxis_title="Net sentiment score")
                st.plotly_chart(chart, width="stretch")
            st.dataframe(filtered, hide_index=True, width="stretch")
            st.download_button(
                "Download filtered rows",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="filtered_movie_analysis.csv",
                mime="text/csv",
            )

st.divider()
st.caption(
    "Source: attached sentiment-analysis notebook outputs. Topic modeling uses "
    "unsupervised clusters; topic labels summarize terms, not verified categories."
)
