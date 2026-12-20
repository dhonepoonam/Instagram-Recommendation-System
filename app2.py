
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Instagram Recommendation System",
    page_icon="📸",
    layout="wide"
)

# Instagram Pink Theme
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #FCE4EC, #F8BBD0, #E1BEE7);
}
h1 { color: #C2185B !important; }
h2, h3 { color: #880E4F !important; }
.stButton button {
    background: linear-gradient(90deg, #E1306C, #833AB4);
    color: white !important;
    border-radius: 12px;
    border: none;
    font-weight: bold;
}
[data-testid="stMetric"] {
    background: #ffffffaa;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# Load Dataset
df = pd.read_csv("dataset/featured_instagram_data.csv")

st.title("📸 Instagram Recommendation System")
st.write("Discover people who share your interests!")
st.divider()

# Recommendation Model
vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(
    df["Interests"].fillna("")
)
similarity = cosine_similarity(matrix)

# User Profile
st.subheader("👤 Your Profile")

user_id = st.selectbox("Select Your User ID", df["User_ID"])

user_index = df.index[df["User_ID"] == user_id][0]
user = df.loc[user_index]

col1, col2, col3 = st.columns(3)
col1.metric("Followers", int(user["Followers"]))
col2.metric("Following", int(user["Following"]))
col3.metric("Total Posts", int(user["Posts"]))

st.write("**Your Interests:**", user["Interests"])

st.divider()

# Category Filter
st.subheader("🔎 Find Your Interest")

categories = ["All Categories"] + sorted(
    df["Preferred_Category"].dropna().unique().tolist()
)

selected_category = st.selectbox(
    "Choose Category",
    categories
)

# Recommendations
if st.button("✨ Recommend Accounts", use_container_width=True):

    scores = list(enumerate(similarity[user_index]))
    scores.sort(key=lambda x: x[1], reverse=True)

    recommendations = []

    for index, score in scores:
        if index == user_index:
            continue

        person = df.iloc[index]

        if selected_category != "All Categories":
            if person["Preferred_Category"] != selected_category:
                continue

        recommendations.append((person, score))

    st.subheader("🌟 People You May Like")

    if not recommendations:
        st.warning("No matching accounts found.")

    else:
        for person, score in recommendations[:5]:

            with st.container(border=True):
                st.subheader("👤 " + str(person["User_ID"]))

                c1, c2, c3 = st.columns(3)
                c1.metric("Followers", int(person["Followers"]))
                c2.metric("Likes", int(person["Likes"]))
                c3.metric("Comments", int(person["Comments"]))

                st.write("**Interests:**", person["Interests"])
                st.write("**Category:**", person["Preferred_Category"])

                st.write(
                    "**Interest Similarity:**",
                    f"{score * 100:.2f}%"
                )
                st.progress(float(score))

st.divider()

st.caption(
    "Developed using Python, Pandas, Scikit-learn, "
    "TF-IDF and Cosine Similarity | AI/ML Project"
)

