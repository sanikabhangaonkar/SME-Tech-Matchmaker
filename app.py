# SME Tech Matchmaker
# built to explore how linear algebra and similarity can help SMEs choose software
# next improvement idea: try learning feature weights from real data instead of fixed scores


import numpy as np
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA


# Import database
from data import software_names, software_matrix

# Import math logic
from logic import (
    calculate_scores,
    calculate_similarity,
    calculate_probabilities,
    get_best_recommendation
)


# PAGE TITLE


st.title("SME Tech Matchmaker")

st.write("Answer the questions below to get software recommendations.")


# DASHBOARD LAYOUT


left_column, right_column = st.columns([1, 1])


# USER INPUT SECTION (LEFT)


with left_column:

    st.header("Business Requirements")

    cost = st.slider("Low Cost Importance", 1, 10, 5)

    ease = st.slider("Ease of Use Importance", 1, 10, 5)

    customer = st.slider("Customer Management Importance", 1, 10, 5)

    operations = st.slider(
        "Operations / Project Management Importance", 1, 10, 5)

    automation = st.slider("Automation Importance", 1, 10, 5)

    scalability = st.slider("Scalability Importance", 1, 10, 5)

    analytics = st.slider("Analytics Importance", 1, 10, 5)

    communication = st.slider(
        "Communication / Team Collaboration Importance", 1, 10, 5)

    design = st.slider("Design / UI / Creative Importance", 1, 10, 5)

    infrastructure = st.slider("Cloud Infrastructure Importance", 1, 10, 5)


# USER VECTOR


user_vector = np.array([
    cost,
    ease,
    customer,
    operations,
    automation,
    scalability,
    analytics,
    communication,
    design,
    infrastructure
])


# CALCULATION OF RESULTS


scores = calculate_scores(user_vector, software_matrix)

similarities = calculate_similarity(user_vector, software_matrix)

probabilities = calculate_probabilities(scores)

best_software, best_probability, best_similarity = get_best_recommendation(
    probabilities,
    similarities,
    software_names
)

# confidence score based on similarity and probability gap


# Standard deviation of probabilities
prob_std = np.std(probabilities)


# Gap between top two probabilities
sorted_probs = np.sort(probabilities)[::-1]

prob_gap = sorted_probs[0] - sorted_probs[1]


# Confidence score formula

confidence_score = (
    (prob_gap * 100) * 0.6 +
    (best_similarity * 100) * 0.4
)

confidence_score = max(0, min(confidence_score, 100))


# Clamp between 0 and 100
confidence_score = max(0, min(confidence_score, 100))


# Confidence label
if confidence_score > 70:
    confidence_label = "Very High"

elif confidence_score > 50:
    confidence_label = "High"

elif confidence_score > 30:
    confidence_label = "Moderate"

else:
    confidence_label = "Low"


# Feature labels

feature_labels = [
    "Cost",
    "Ease",
    "Customer",
    "Operations",
    "Automation",
    "Scalability",
    "Analytics",
    "Communication",
    "Design",
    "Infrastructure"
]


# best software vector
best_index = software_names.index(best_software)

best_software_vector = software_matrix[best_index]


# FEATURE CONTRIBUTION CALCULATION


# Element-wise multiplication (dot product components)
feature_contributions = user_vector * best_software_vector


# Convert to percentage contribution
total_contribution = np.sum(feature_contributions)

feature_contribution_percent = (
    feature_contributions / total_contribution
) * 100


# Contribution table
contribution_data = pd.DataFrame({
    "Feature": feature_labels,
    "Contribution (%)": feature_contribution_percent
})


# Sort descending
contribution_data = contribution_data.sort_values(
    by="Contribution (%)",
    ascending=False
)


# FEATURE CONTRIBUTION ANALYSIS


# Element-wise multiplication shows contribution of each feature
feature_contributions = user_vector * best_software_vector

# Convert to percentage contribution
total_contribution = np.sum(feature_contributions)

feature_contribution_percent = (
    feature_contributions / total_contribution) * 100


# CHART DATA


# RANKING TABLE DATA


ranking_data = pd.DataFrame({
    "Software": software_names,
    "Match Probability (%)": probabilities * 100,
    "Similarity Score": similarities
})


# Probability descending
ranking_data = ranking_data.sort_values(
    by="Match Probability (%)",
    ascending=False
)


# Reset index and rank column
ranking_data = pd.DataFrame({
    "Software": software_names,
    "Match Probability (%)": probabilities * 100,
    "Similarity Score": similarities
})

ranking_data = ranking_data.sort_values(
    by="Match Probability (%)",
    ascending=False
).reset_index(drop=True)

# Create Rank as column, not index
ranking_data.insert(0, "Rank", range(1, len(ranking_data) + 1))


# RESULTS (RIGHT)


with right_column:

    st.header("Recommendation Result")

    st.success(f"Recommended Software: {best_software}")

    st.metric(
        label="Match Probability",
        value=f"{round(best_probability, 2)}%"
    )

    st.metric(
        label="Similarity Score",
        value=f"{round(best_similarity, 3)}"
    )

    st.metric(
        label="Recommendation Confidence",
        value=f"{round(confidence_score, 1)}% ({confidence_label})"
    )

    st.subheader("Software Match Probability Comparison")

    st.bar_chart(ranking_data.set_index("Software")["Match Probability (%)"])


# RADAR CHART


st.subheader("Feature Match Analysis (Radar Chart)")


# Radar chart figure
fig = go.Figure()


# User vector
fig.add_trace(go.Scatterpolar(
    r=user_vector,
    theta=feature_labels,
    fill='toself',
    name='Your Requirements'
))


# Best software vector
fig.add_trace(go.Scatterpolar(
    r=best_software_vector,
    theta=feature_labels,
    fill='toself',
    name=best_software
))


# Layout
fig.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 10]
        )
    ),
    showlegend=True
)


# Display in Streamlit
st.plotly_chart(fig)


# EXPLANATION ENGINE


st.subheader("Why this software was recommended")


# Sorting of features by contribution
sorted_indices = np.argsort(feature_contribution_percent)[::-1]


# Shows top 3 contributing features
for i in range(3):

    feature_index = sorted_indices[i]

    feature_name = feature_labels[feature_index]

    contribution_value = feature_contribution_percent[feature_index]

    st.write(
        f"{feature_name} contributed {contribution_value:.1f}% to the recommendation"
    )


# Overall explanation summary
st.info(
    f"{best_software} was selected because it best aligns with your business priorities "
    f"based on vector similarity and weighted feature contribution analysis."
)


# FEATURE CONTRIBUTION TABLE


st.subheader("Feature Contribution Breakdown")

st.dataframe(
    contribution_data,
    use_container_width=True
)

# Contribution chart

st.subheader("Feature Contribution Visualization")

st.bar_chart(
    contribution_data.set_index("Feature")
)


# RANKING TABLE


st.subheader("Full Software Ranking")

st.dataframe(
    ranking_data,
    use_container_width=True
)


# PCA VISUALIZATION


st.subheader("Software Feature Space Visualization (PCA)")


# Software matrix and user vector
combined_data = np.vstack([software_matrix, user_vector])


# using PCA to reduce dimensions so software similarity can be visualized in 2D

pca = PCA(n_components=2)

pca_result = pca.fit_transform(combined_data)


# Software and user points
software_points = pca_result[:-1]

user_point = pca_result[-1]


# scatter plot
pca_fig = go.Figure()


# Software points
pca_fig.add_trace(go.Scatter(

    x=software_points[:, 0],
    y=software_points[:, 1],

    mode='markers+text',

    text=software_names,

    textposition="top center",

    name="Software",

    marker=dict(size=10)

))


# User point
pca_fig.add_trace(go.Scatter(

    x=[user_point[0]],
    y=[user_point[1]],

    mode='markers+text',

    text=["Your Requirements"],

    textposition="top center",

    name="User",

    marker=dict(size=15, symbol="star")

))


# Layout
pca_fig.update_layout(

    xaxis_title="Principal Component 1",

    yaxis_title="Principal Component 2",

    showlegend=True

)


# Chart
st.plotly_chart(pca_fig)

explained_variance = pca.explained_variance_ratio_.sum() * 100

st.info(
    f"The PCA plot reduces 10-dimensional feature space into 2 principal components, "
    f"explaining {explained_variance:.1f}% of the total variance in software characteristics."
)

st.subheader("Business Impact")

st.success(
    "This decision-support system enables SMEs to reduce software evaluation time "
    "by systematically analyzing multi-dimensional business requirements using "
    "quantitative vector similarity and probability modeling, improving decision accuracy "
    "and reducing procurement research effort."
)
