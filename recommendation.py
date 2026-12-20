import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Dataset
df = pd.read_csv("dataset/featured_instagram_data.csv")

# Convert Interests into Numerical Features
vectorizer = TfidfVectorizer()
interest_matrix = vectorizer.fit_transform(df["Interests"])

# Calculate Similarity
similarity = cosine_similarity(interest_matrix)

# Select User
user_id = "U001"

user_index = df[df["User_ID"] == user_id].index[0]

# Get Similar Users
scores = list(enumerate(similarity[user_index]))

# Sort Recommendations
scores = sorted(scores, key=lambda x: x[1], reverse=True)

print("Recommended Instagram Accounts:")

count = 0

for index, score in scores:
    if index != user_index:
        print(df.iloc[index]["User_ID"], "Similarity:", round(score, 2))
        count += 1

    if count == 5:
        break
        # Model Evaluation

from sklearn.metrics import precision_score

# Top 5 recommendations
recommended_indices = [index for index, score in scores if index != user_index][:5]

print("\nModel Evaluation:")
print("Total Recommendations:", len(recommended_indices))

print("Average Similarity Score:",
      round(sum(similarity[user_index][i] for i in recommended_indices) / 5, 2))

print("\nRecommended Users:")
for i in recommended_indices:
    print(df.iloc[i]["User_ID"])
# Test Recommendations for Multiple Users

test_users = ["U001", "U002", "U003"]

for user_id in test_users:

    user_index = df[df["User_ID"] == user_id].index[0]

    scores = list(enumerate(similarity[user_index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommendations for:", user_id)

    count = 0

    for index, score in scores:
        if index != user_index:
            print(df.iloc[index]["User_ID"],
                  "Similarity:", round(score, 2))
            count += 1

        if count == 5:
            break


