

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Configuration
st.set_page_config(
    page_title="Instagram Recommendation System",
    page_icon="📸",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("dataset/featured_instagram_data.csv")

# Title
st.title("📸 Instagram Recommendation System")
st.write("Discover people with similar interests!")

st.divider()

# Machine Learning Model
vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(df["Interests"])
similarity = cosine_similarity(matrix)

# User Selection
st.subheader("👤 Your Profile")

user_id = st.selectbox("Select Your User ID", df["User_ID"])

user_index = df[df["User_ID"] == user_id].index[0]
user = df.iloc[user_index]

# User Information
col1, col2, col3 = st.columns(3)

col1.metric("Followers", int(user["Followers"]))
col2.metric("Following", int(user["Following"]))
col3.metric("Total Posts", int(user["Posts"]))

st.write("**Your Interests:**", user["Interests"])

st.divider()

# Recommendation Button
if st.button("✨ Recommend Accounts", use_container_width=True):

    scores = list(enumerate(similarity[user_index]))
    scores.sort(key=lambda x: x[1], reverse=True)

    st.subheader("🌟 People You May Like")

    count = 0

    for index, score in scores:

        if index != user_index:

            person = df.iloc[index]

            with st.container(border=True):

                st.subheader("👤 " + person["User_ID"])

                col1, col2 = st.columns(2)

                col1.metric(
                    "Followers",
                    int(person["Followers"])
                )

                col2.metric(
                    "Likes",
                    int(person["Likes"])
                )

                st.write("**Interests:**", person["Interests"])

                st.write(
                    "Similarity:",
                    str(round(score * 100, 2)) + "%"
                )

                st.progress(float(score))

            count += 1

        if count == 5:
            break

st.divider()

st.caption("AI/ML Project | Instagram Account Recommendation System")

