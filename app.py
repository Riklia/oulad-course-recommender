from pathlib import Path

import pandas as pd
import streamlit as st

from src.load_config import load_config
from src.telemetry import FeedbackLogger, RecommendationLogger


CONFIG_PATH = "configs/hybrid_default.yaml"


@st.cache_data
def load_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def get_user_profile(users: pd.DataFrame, user_id: int) -> pd.Series | None:
    matched = users[users["user_id"] == user_id]

    if matched.empty:
        return None

    return matched.iloc[0]


def get_user_recommendations(
    recommendations: pd.DataFrame,
    user_id: int,
    top_k: int,
) -> pd.DataFrame:
    return (
        recommendations[recommendations["user_id"] == user_id]
        .sort_values("rank")
        .head(top_k)
        .copy()
    )


def get_user_history(interactions: pd.DataFrame, user_id: int) -> pd.DataFrame:
    return (
        interactions[interactions["user_id"] == user_id]
        .sort_values("interaction_score", ascending=False)
        .copy()
    )


def inject_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2.0rem;
                padding-bottom: 2rem;
                max-width: 1280px;
            }

            h1 {
                font-size: 2.1rem !important;
                letter-spacing: -0.02em;
                margin-bottom: 0.25rem;
            }

            h2, h3 {
                letter-spacing: -0.01em;
            }

            .stButton > button {
                border-radius: 8px;
                padding: 0.40rem 0.8rem;
            }

            div[data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 12px;
                padding: 0.75rem 0.9rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_user_profile_sidebar(user_profile: pd.Series | None) -> None:
    st.sidebar.subheader("User profile")

    if user_profile is None:
        st.sidebar.warning("User profile was not found.")
        return

    profile_fields = [
        ("User ID", "user_id"),
        ("Gender", "gender"),
        ("Region", "region"),
        ("Education", "highest_education"),
        ("IMD band", "imd_band"),
        ("Age band", "age_band"),
        ("Previous attempts", "num_of_prev_attempts"),
        ("Studied credits", "studied_credits"),
        ("Disability", "disability"),
    ]

    for label, column in profile_fields:
        if column not in user_profile.index:
            continue

        value = user_profile[column]
        if pd.isna(value):
            value = "n/a"

        st.sidebar.caption(label)
        st.sidebar.write(value)


def render_user_summary_sidebar(user_history: pd.DataFrame) -> None:
    st.sidebar.subheader("Learning summary")

    if user_history.empty:
        st.sidebar.info("No learning history found.")
        return

    total_courses = user_history["item_id"].nunique()
    total_clicks = int(user_history["total_clicks"].sum())
    avg_interaction_score = user_history["interaction_score"].mean()

    st.sidebar.metric("Known courses", total_courses)
    st.sidebar.metric("Total clicks", total_clicks)
    st.sidebar.metric("Avg. interaction score", f"{avg_interaction_score:.3f}")


def build_recommendation_table(user_recommendations: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "rank",
        "item_id",
        "code_module",
        "code_presentation",
        "final_score",
        "als_score_normalized",
        "popularity_score",
        "bayesian_score",
        "module_affinity_score",
        "explanation",
    ]

    existing_columns = [
        column for column in columns if column in user_recommendations.columns
    ]

    table = user_recommendations[existing_columns].copy()

    rename_map = {
        "rank": "Rank",
        "item_id": "Course",
        "code_module": "Module",
        "code_presentation": "Presentation",
        "final_score": "Final score",
        "als_score_normalized": "ALS",
        "popularity_score": "Popularity",
        "bayesian_score": "Bayesian",
        "module_affinity_score": "Module affinity",
        "explanation": "Explanation",
    }

    return table.rename(columns=rename_map)


def render_feedback_buttons(
    feedback_logger: FeedbackLogger,
    recommendation: dict,
    key_prefix: str,
) -> None:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("👍 Like", key=f"{key_prefix}_like", use_container_width=True):
            feedback_logger.log_event(recommendation, "like")
            st.success("Logged like event.")

    with col2:
        if st.button("👎 Dislike", key=f"{key_prefix}_dislike", use_container_width=True):
            feedback_logger.log_event(recommendation, "dislike")
            st.success("Logged dislike event.")

    with col3:
        if st.button("🎓 Enroll", key=f"{key_prefix}_enroll", use_container_width=True):
            feedback_logger.log_event(recommendation, "enroll")
            st.success("Logged enroll event.")

    with col4:
        if st.button("✅ Complete", key=f"{key_prefix}_complete", use_container_width=True):
            feedback_logger.log_event(recommendation, "complete")
            st.success("Logged complete event.")


def render_selected_recommendation(
    user_recommendations: pd.DataFrame,
    feedback_logger: FeedbackLogger,
    selected_user_id: int,
) -> None:
    if user_recommendations.empty:
        st.warning("No recommendations found for this user.")
        return

    course_options = {
        f"Rank {int(row['rank'])}: {row['item_id']}": row["item_id"]
        for _, row in user_recommendations.iterrows()
    }

    selected_label = st.selectbox(
        "Inspect recommendation",
        list(course_options.keys()),
    )
    selected_item = course_options[selected_label]

    row = user_recommendations[
        user_recommendations["item_id"] == selected_item
    ].iloc[0]

    with st.container(border=True):
        st.markdown(f"### Rank {int(row['rank'])}: {row['item_id']}")
        st.caption(
            f"Module {row['code_module']} · Presentation {row['code_presentation']}"
        )
        st.write(row["explanation"])

    score_columns = st.columns(5)
    score_columns[0].metric("Final score", f"{row['final_score']:.3f}")
    score_columns[1].metric("ALS", f"{row['als_score_normalized']:.3f}")
    score_columns[2].metric("Popularity", f"{row['popularity_score']:.3f}")
    score_columns[3].metric("Bayesian", f"{row['bayesian_score']:.3f}")
    score_columns[4].metric("Module affinity", f"{row['module_affinity_score']:.3f}")

    render_feedback_buttons(
        feedback_logger=feedback_logger,
        recommendation=row.to_dict(),
        key_prefix=f"{selected_user_id}_{row['item_idx']}",
    )


def build_contribution_table(
    selected_row: pd.Series,
    config: dict,
) -> pd.DataFrame:
    components = config["scoring"]["components"]
    enabled_components = {
        name: component
        for name, component in components.items()
        if component.get("enabled", False)
    }

    total_weight = sum(
        float(component["weight"])
        for component in enabled_components.values()
    )

    rows = []

    for component_name, component_config in enabled_components.items():
        column_name = component_config["column"]
        raw_weight = float(component_config["weight"])

        if total_weight > 0 and config["scoring"].get("normalize_weights", True):
            effective_weight = raw_weight / total_weight
        else:
            effective_weight = raw_weight

        score_value = float(selected_row[column_name])
        weighted_score = effective_weight * score_value

        rows.append({
            "component": component_name,
            "column": column_name,
            "configured_weight": raw_weight,
            "effective_weight": effective_weight,
            "score": score_value,
            "weighted_score": weighted_score,
        })

    return pd.DataFrame(rows)


def render_recommendations_tab(
    user_recommendations: pd.DataFrame,
    selected_user_id: int,
    feedback_logger: FeedbackLogger,
) -> None:
    st.subheader("Recommended courses")

    recommendation_table = build_recommendation_table(user_recommendations)

    st.dataframe(
        recommendation_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Final score": st.column_config.NumberColumn(format="%.3f"),
            "ALS": st.column_config.NumberColumn(format="%.3f"),
            "Popularity": st.column_config.NumberColumn(format="%.3f"),
            "Bayesian": st.column_config.NumberColumn(format="%.3f"),
            "Module affinity": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.subheader("Recommendation details")
    render_selected_recommendation(
        user_recommendations=user_recommendations,
        feedback_logger=feedback_logger,
        selected_user_id=selected_user_id,
    )

def render_scoring_diagnostics_tab(
    user_recommendations: pd.DataFrame,
    config: dict,
) -> None:
    st.subheader("Score breakdown")

    if user_recommendations.empty:
        st.warning("No recommendations found for this user.")
        return

    selected_item = st.selectbox(
        "Recommended item",
        user_recommendations["item_id"].tolist(),
        key="diagnostics_selected_item",
    )

    selected_row = user_recommendations[
        user_recommendations["item_id"] == selected_item
    ].iloc[0]

    st.markdown(
        f"**Selected recommendation:** Rank {int(selected_row['rank'])}: "
        f"`{selected_row['item_id']}`"
    )

    st.write(selected_row["explanation"])

    contribution_df = build_contribution_table(
        selected_row=selected_row,
        config=config,
    )

    contribution_df = contribution_df.copy()
    contribution_df["score"] = contribution_df["score"].round(4)
    contribution_df["effective_weight"] = contribution_df["effective_weight"].round(3)
    contribution_df["weighted_score"] = contribution_df["weighted_score"].round(4)

    display_df = contribution_df[
        [
            "component",
            "score",
            "effective_weight",
            "weighted_score",
        ]
    ].rename(
        columns={
            "component": "Component",
            "score": "Component score",
            "effective_weight": "Weight",
            "weighted_score": "Contribution",
        }
    )

    total_score = contribution_df["weighted_score"].sum()

    summary_cols = st.columns(3)
    summary_cols[0].metric("Final score", f"{selected_row['final_score']:.3f}")
    summary_cols[1].metric("Sum of contributions", f"{total_score:.3f}")
    summary_cols[2].metric("Top component", display_df.iloc[display_df["Contribution"].idxmax()]["Component"])

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Component score": st.column_config.NumberColumn(format="%.4f"),
            "Weight": st.column_config.NumberColumn(format="%.3f"),
            "Contribution": st.column_config.ProgressColumn(
                min_value=0.0,
                max_value=max(display_df["Contribution"].max(), 0.001),
                format="%.4f",
            ),
        },
    )

    st.subheader("Raw telemetry")

    raw_columns = [
        "rank",
        "item_id",
        "code_module",
        "code_presentation",
        "als_score",
        "als_score_normalized",
        "popularity_score",
        "bayesian_score",
        "module_affinity_score",
        "final_score",
    ]

    existing_raw_columns = [
        column for column in raw_columns
        if column in user_recommendations.columns
    ]

    st.dataframe(
        user_recommendations[existing_raw_columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "als_score": st.column_config.NumberColumn(format="%.5f"),
            "als_score_normalized": st.column_config.NumberColumn(format="%.3f"),
            "popularity_score": st.column_config.NumberColumn(format="%.3f"),
            "bayesian_score": st.column_config.NumberColumn(format="%.3f"),
            "module_affinity_score": st.column_config.NumberColumn(format="%.3f"),
            "final_score": st.column_config.NumberColumn(format="%.3f"),
        },
    )

def render_user_history_tab(
    user_history: pd.DataFrame,
) -> None:
    st.subheader("User learning history")

    history_columns = [
        "item_id",
        "code_module",
        "code_presentation",
        "final_result",
        "total_clicks",
        "active_days",
        "avg_assessment_score",
        "interaction_score",
    ]

    existing_history_columns = [
        column for column in history_columns
        if column in user_history.columns
    ]

    st.dataframe(
        user_history[existing_history_columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "interaction_score": st.column_config.NumberColumn(format="%.3f"),
            "avg_assessment_score": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def main():
    st.set_page_config(
        page_title="OULAD Course Recommender",
        layout="wide",
    )
    inject_css()

    config = load_config(CONFIG_PATH)
    processed_path = Path(config["data"]["processed_path"])
    logs_path = Path(config["data"]["logs_path"])

    recommendations = load_parquet(str(processed_path / "recommendations.parquet"))
    users = load_parquet(str(processed_path / "users.parquet"))
    interactions = load_parquet(str(processed_path / "interactions.parquet"))

    model_version = config["project"]["model_version"]
    config_name = Path(CONFIG_PATH).stem

    recommendation_logger = RecommendationLogger(
        log_path=logs_path / "recommendation_logs.csv",
        model_version=model_version,
        config_name=config_name,
    )

    feedback_logger = FeedbackLogger(
        log_path=logs_path / "feedback_events.csv",
        model_version=model_version,
        config_name=config_name,
    )

    st.title("Personalized Course Recommendation System")
    st.caption(
        "The system recommends learning modules for a selected student using their "
        "previous activity, course outcomes, and configurable ranking signals."
    )

    user_ids = sorted(recommendations["user_id"].dropna().unique().tolist())

    with st.sidebar:
        st.header("Controls")
        selected_user_id = st.selectbox("User ID", user_ids)
        top_k = st.slider("Top-K recommendations", min_value=3, max_value=10, value=5)
        log_impressions = st.checkbox("Log impressions", value=False)

    user_recommendations = get_user_recommendations(
        recommendations=recommendations,
        user_id=selected_user_id,
        top_k=top_k,
    )
    user_profile = get_user_profile(users, selected_user_id)
    user_history = get_user_history(interactions, selected_user_id)

    with st.sidebar:
        st.divider()
        render_user_profile_sidebar(user_profile)

        st.divider()
        render_user_summary_sidebar(user_history)

    if log_impressions and not user_recommendations.empty:
        recommendation_logger.log_many(user_recommendations.to_dict("records"))

    recommendations_tab, diagnostics_tab, history_tab = st.tabs([
        "Recommendations",
        "Scoring diagnostics",
        "User history",
    ])

    with recommendations_tab:
        render_recommendations_tab(
            user_recommendations=user_recommendations,
            selected_user_id=selected_user_id,
            feedback_logger=feedback_logger,
        )

    with diagnostics_tab:
        render_scoring_diagnostics_tab(
            user_recommendations=user_recommendations,
            config=config,
        )

    with history_tab:
        render_user_history_tab(user_history=user_history)


if __name__ == "__main__":
    main()
