#!/usr/bin/env python
# coding: utf-8

# ! pip install kagglehub

# In[48]:


import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[49]:


df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "jillanisofttech/updated-resume-dataset",
    "UpdatedResumeDataSet.csv"
)

print(df.head())


# In[51]:


df.shape


# In[52]:


df.head()


# In[53]:


df.info()


# In[54]:


df.describe()


# In[55]:


df.isnull().sum()


# In[56]:


df['Resume'] = df['Resume'].astype(str).apply(len)

print(df[['Category', 'Resume']].head())


# In[46]:


plt.figure(figsize=(8, 5))

sns.boxplot(y=df['Resume'], color='skyblue')

plt.title('Boxplot of Resume Length')
plt.ylabel('Resume Length (Characters)')

plt.show()


# In[47]:


plt.figure(figsize=(8, 5))

plt.hist(df['Resume'], bins=20, color='orange', edgecolor='black')

plt.title('Histogram of Resume Length')
plt.xlabel('Resume Length (Characters)')
plt.ylabel('Frequency')

plt.show()


# In[ ]:





# In[ ]:




