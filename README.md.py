# 📸 Instagram Recommendation System

## Project Overview
The Instagram Recommendation System is a Python-based Machine Learning project that recommends Instagram-style accounts based on users' similar interests.

It uses content-based filtering to identify users with similar interests and suggest relevant accounts.

## Features
- User Profile Selection
- Instagram-style Pink-Purple Theme
- Followers, Following and Posts Display
- Interest Category Filter
- Top 5 Account Recommendations
- Similarity Score Visualization

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit
- TF-IDF Vectorization
- Cosine Similarity

## Machine Learning Approach
- TF-IDF converts user interests into numerical features.
- Cosine Similarity measures the similarity between user interests.
- The system recommends accounts with the highest similarity scores.

## Dataset
This project uses a self-created sample dataset containing 100 synthetic user records. It is not real Instagram user data.

## How to Run the Project

1. Install the required libraries:

```bash
pip install streamlit pandas scikit-learn
```

2. Run the application:

```bash
python -m streamlit run app2.py
```

## Project Type
AI/ML | Content-Based Recommendation System

## Developed By
Poonam Dhone