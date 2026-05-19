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
    )


def get_user_history(interactions: pd.DataFrame, user_id: int) -> pd.DataFrame:
    return (
        interactions[interactions["user_id"] == user_id]
        .sort_values("interaction_score", ascending=False)
    )


def render_feedback_buttons(
    feedback_logger: FeedbackLogger,
    recommendation: dict,
    key_prefix: str,
) -> None:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("👍 Like", key=f"{key_prefix}_like"):
            feedback_logger.log_event(recommendation, "like")
            st.success("Logged like event.")

    with col2:
        if st.button("👎 Dislike", key=f"{key_prefix}_dislike"):
            feedback_logger.log_event(recommendation, "dislike")
            st.success("Logged dislike event.")

    with col3:
        if st.button("🎓 Enroll", key=f"{key_prefix}_enroll"):
            feedback_logger.log_event(recommendation, "enroll")
            st.success("Logged enroll event.")

    with col4:
        if st.button("✅ Complete", key=f"{key_prefix}_complete"):
            feedback_logger.log_event(recommendation, "complete")
            st.success("Logged complete event.")


def main():
    st.set_page_config(
        page_title="OULAD Course Recommender",
        page_icon="🎓",
        layout="wide",
    )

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

    st.title("🎓 Personalized Course Recommendation System")
    st.caption(
        "The system recommends learning modules for a selected student using their "
        "previous activity, course outcomes, and configurable ranking signals."
    )

    user_ids = sorted(recommendations["user_id"].dropna().unique().tolist())

    with st.sidebar:
        st.header("Controls")
        selected_user_id = st.selectbox("User ID", user_ids)
        top_k = st.slider("Top-K recommendations", min_value=3, max_value=10, value=5)
        log_impressions = st.checkbox("Log impressions", value=True)

    user_profile = get_user_profile(users, selected_user_id)
    user_recommendations = get_user_recommendations(
        recommendations,
        selected_user_id,
        top_k,
    )
    user_history = get_user_history(interactions, selected_user_id)

    if log_impressions and not user_recommendations.empty:
        recommendation_logger.log_many(user_recommendations.to_dict("records"))

    tab1, tab2, tab3 = st.tabs([
        "Recommendations",
        "Developer telemetry",
        "Learning history",
    ])

    with tab1:
        st.subheader("User profile")

        if user_profile is not None:
            profile_cols = [
                "user_id",
                "gender",
                "region",
                "highest_education",
                "imd_band",
                "age_band",
                "num_of_prev_attempts",
                "studied_credits",
                "disability",
            ]
            existing_profile_cols = [
                col for col in profile_cols if col in user_profile.index
            ]
            st.dataframe(
                pd.DataFrame([user_profile[existing_profile_cols]]),
                use_container_width=True,
            )

        st.subheader("Recommended courses")

        if user_recommendations.empty:
            st.warning("No recommendations found for this user.")
        else:
            for _, row in user_recommendations.iterrows():
                recommendation = row.to_dict()

                with st.container(border=True):
                    st.markdown(
                        f"### #{int(row['rank'])} — {row['item_id']}"
                    )
                    st.write(row["explanation"])

                    metric_cols = st.columns(5)
                    metric_cols[0].metric("Final score", f"{row['final_score']:.3f}")
                    metric_cols[1].metric("ALS", f"{row['als_score_normalized']:.3f}")
                    metric_cols[2].metric("Popularity", f"{row['popularity_score']:.3f}")
                    metric_cols[3].metric("Bayesian", f"{row['bayesian_score']:.3f}")
                    metric_cols[4].metric("Module", f"{row['module_affinity_score']:.3f}")

                    render_feedback_buttons(
                        feedback_logger=feedback_logger,
                        recommendation=recommendation,
                        key_prefix=f"{selected_user_id}_{row['item_idx']}",
                    )

    with tab2:
        st.subheader("Score breakdown")

        telemetry_cols = [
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
            "explanation",
        ]

        st.dataframe(
            user_recommendations[telemetry_cols],
            use_container_width=True,
        )

        st.subheader("Component contribution")

        selected_item = st.selectbox(
            "Recommended item",
            user_recommendations["item_id"].tolist(),
        )

        selected_row = user_recommendations[
            user_recommendations["item_id"] == selected_item
        ].iloc[0]

        components = config["scoring"]["components"]
        contribution_rows = []

        for component_name, component_config in components.items():
            if not component_config.get("enabled", False):
                continue

            column_name = component_config["column"]
            raw_weight = float(component_config["weight"])
            score_value = float(selected_row[column_name])

            contribution_rows.append({
                "component": component_name,
                "column": column_name,
                "weight": raw_weight,
                "score": score_value,
                "weighted_score": raw_weight * score_value,
            })

        contribution_df = pd.DataFrame(contribution_rows)
        st.dataframe(contribution_df, use_container_width=True)
        st.bar_chart(contribution_df.set_index("component")["weighted_score"])

    with tab3:
        st.subheader("User learning history")

        history_cols = [
            "item_id",
            "code_module",
            "code_presentation",
            "final_result",
            "total_clicks",
            "active_days",
            "avg_assessment_score",
            "interaction_score",
        ]

        existing_history_cols = [
            col for col in history_cols if col in user_history.columns
        ]

        st.dataframe(
            user_history[existing_history_cols],
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
