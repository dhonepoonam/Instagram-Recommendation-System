import pandas as pd
#load dataset
df=pd.read_csv("dataset/instagram_recommendation_dataset_100_rows (1).csv" )
print("First five rows")
print(df.head())
#dataset information
print("\nDataset Information :")
print(df.info())

#Dataset Shape
print("\nDataset Shape:")
#check missing values
print(df.shape)
#chek missing values
print(df.isnull().sum())
#Statistical analysis
print(df.describe())
#Gender Distribution
print(df["Gender"].value_counts())
#Most Popular Interest
print(df["Preferred_Category"].value_counts())
#TOP 10 Users by Followers
print(df.nlargest(10,"Followers")[["User_ID","Followers"]])
import matplotlib.pyplot as plt
import seaborn as sns
#Followers Distribution
sns.histplot(df["Followers"])
plt.title("Followers Distribution")
plt.show()
#Preferred Category
sns.countplot(data=df,x="Preferred_Category")
plt.xticks(rotation=45)
plt.title("Preferred Category Distribution")
plt.tight_layout()
plt.show()

#Data Cleaning
df.duplicated().sum()
#check missing values
print(df.isnull().sum())
df=df.drop_duplicates()
df=df.dropna()
print(df.shape)
df.to_csv(index=False)
print("\nDataset Cleaning Completed!")

#Feature Engineering
#Engagement Rate
df["Engagement_Rate"]=((df["Likes"]+df["Comments"])/df["Followers"].replace(0,1))*100
#Followers Following Ratio
df["Follower_Ratio"]=(df["Followers"]/df["Following"].replace(0,1))
#interest Count
df["Interest_Count"]=df["Interests"].apply(lambda x:len(x.split(",")))
#Display New Features
print("\nNew Features:")
print(df[["User_ID","Engagement_Rate","Follower_Ratio","Interest_Count"]].head())
#Save Updated Dataset
df.to_csv("dataset/featured_instagram_data.csv",index=False)
print("\nFeature Engineering Completed!")
