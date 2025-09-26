#!/usr/bin/env python
# coding: utf-8

# In[49]:


import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import matplotlib.pyplot as plt


# In[38]:


# Load data frame
df = pd.read_csv("medical_clean.csv")


# In[39]:


# Remove all duplicate rows from the data frame
df.drop_duplicates(inplace=True)


# In[40]:


# Remove all rows with NA or missing values from the data frame
df.dropna(inplace=True)


# In[41]:


# Encode categorical variables
# Ordinal Encoding for complication_risk using mapping
Complicationrisk_categories = {'Low': 1, 'Medium': 2, 'High': 3}
df['Complication_risk'] = df['Complication_risk'].str.strip()
df['Complication_risk'] = df['Complication_risk'].map(Complicationrisk_categories)


# In[42]:


# Encode categorical variables
# Nominal Encoding for Stroke, Overweight, ReAdmis, and Initial_admin using get_dummies
# Drop the first column to avoid redundancy
df = pd.get_dummies(df, columns=['Stroke'], drop_first=True)
df = pd.get_dummies(df, columns=['Overweight'], drop_first=True)
df = pd.get_dummies(df, columns=['ReAdmis'], drop_first=True)
df = pd.get_dummies(df, columns=['Initial_admin'], drop_first=True)


# In[43]:


# Rename the new columns for Initial_admin for clarity/ease of understanding
df.rename(columns={'Initial_admin_Emergency Admission': 'Initial_admin_emergency', 
                   'Initial_admin_Observation Admission': 'Initial_admin_observation'}, inplace=True)


# In[44]:


# Create new data frame that only uses the relevant variables from the data set
df_final = df[['ReAdmis_Yes', 'Income', 'TotalCharge', 'Age', 'Complication_risk', 'Stroke_Yes', 'Overweight_Yes',
              'Initial_admin_emergency', 'Initial_admin_observation']]


# In[45]:


# Export the new data frame to a .csv file
df_final.to_csv('cleaned_medical_clean_task2.csv')


# In[ ]:


# Standardize numeric variables via z-score for use in clustering algorithm
scaler = StandardScaler()
columns_to_std = ['Income', 'TotalCharge', 'Age']
df_final[columns_to_std] = scaler.fit_transform(df_final[columns_to_std])


# In[47]:


# Export the final standardized data frame to a .csv file
df_final.to_csv('cleaned_std_medical_clean_task2.csv')


# In[50]:


# Perform hierarchical clustering on the data set
Z = linkage(df_final, method='ward', metric='euclidean')


# In[52]:


# Plot dendrogram to determine optimal number of clusters
# We can determine there are main 3 clusters
plt.figure(figsize=(8, 5))
dendrogram(Z, labels=df_final.index.tolist())
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Patients")
plt.ylabel("Distance")
plt.show()


# In[61]:


# Choose number of clusters via visual inspection of the dendrogram, deciding to cut a horizontal line to determine clusters
# 3 clusters makes the most sense given the large gap between ~100 and ~130
# Thus, we assign each patient to a cluster based on their attributes
clusters = fcluster(Z, t=3, criterion='maxclust')
df_final['Clusters'] = clusters
print(df_final)


# In[ ]:




