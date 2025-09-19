#!/usr/bin/env python
# coding: utf-8

# In[114]:


import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV


# In[115]:


# Load data frame
df = pd.read_csv("medical_clean.csv")


# In[116]:


# Remove all duplicate rows from the data frame
df.drop_duplicates(inplace=True)


# In[117]:


# Remove all rows with NA or missing values from the data frame
df.dropna(inplace=True)


# In[118]:


# Encode categorical variables
# Ordinal Encoding for complication_risk using mapping
Complicationrisk_categories = {'Low': 1, 'Medium': 2, 'High': 3}
df['Complication_risk'] = df['Complication_risk'].str.strip()
df['Complication_risk'] = df['Complication_risk'].map(Complicationrisk_categories)


# In[119]:


# Encode categorical variables
# Nominal Encoding for Stroke and Overweight using get_dummies
# Drop the first column to avoid redundancy
df = pd.get_dummies(df, columns=['Stroke'], drop_first=True)
df = pd.get_dummies(df, columns=['Overweight'], drop_first=True)


# In[120]:


# Create new data frame that only uses the relevant variables from the data set
df_final = df[['ReAdmis', 'Income', 'TotalCharge', 'Age', 'Complication_risk', 'Stroke_Yes', 'Overweight_Yes']]


# In[29]:


# Export the new data frame to a .csv file
df_final.to_csv('cleaned_medical_clean.csv')


# In[121]:


# FIX SO THAT THERE IS TRAINING, TEST, AND VALIDATION SET. 
# Split the data into a training set, validation set and a testing set
# Initial training set is 80% of the data set, and validation set is 25% of that; testing set is the remaining 20%
X = df_final.iloc[:, 1:] # Select independent variables (all columns except the last one)
y = df_final.iloc[:, :1] # Select dependent variable (last column)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42) # random_state = 42 for reproducibility

X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42) # 0.25 x 0.8 = 0.2


# In[77]:


# Export the training and testing set as .csv files
# Start by combining the X and Y training sets, as well as the X and Y testing sets
train_set = pd.concat([X_train, y_train], axis = 1)
validation_set = pd.concat([X_val, y_val], axis = 1)
test_set = pd.concat([X_test, y_test], axis = 1)

train_set.to_csv('task1_train_set.csv', index=False)
validation_set.to_csv('task1_validation_set.csv', index=False)
test_set.to_csv('task1_test_set.csv', index=False)


# In[122]:


# Create the initial model
initial_model = GradientBoostingClassifier(random_state=42)


# In[123]:


# Fit the model on the training data
initial_model.fit(X_train, y_train)

# Predict on the training set
y_pred_train = initial_model.predict(X_train)

# Generate classification report
report = classification_report(y_train, y_pred_train)

# Calculate AUC-ROC score
y_pred_proba = initial_model.predict_proba(X_train)[:, 1]
auc_roc = roc_auc_score(y_train, y_pred_proba)

# Calculate accuracy score
accuracy = accuracy_score(y_train, y_pred_train)

# Calculate confusion matrix
cm = confusion_matrix(y_train, y_pred_train)


# In[124]:


# Report results of initial model
print(f"Classification Report:\n {report}")
print(f"AUC-ROC Score: {auc_roc}")
print(f"Accuracy: {accuracy: .4f}")
print(f"Confusion Matrix:\n {cm}")


# In[125]:


# Check initial list of hyperparameters and default values
print(initial_model.get_params())


# In[107]:


# Perform GridSearch to tune hyperparameters
# First, we define the hyperparameter grid
# We choose these hyperparameters as they are usually the ones that matter the most for gradient boosting algorithms
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5],
    'subsample': [0.8, 1.0],
    'max_features': ['sqrt', 'log2'],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}


# In[108]:


# Then, we set up the grid search (method of choice for hyperparameter tuning)
grid_search = GridSearchCV(
    estimator=initial_model,
    param_grid=param_grid,
    scoring='roc_auc',   
    cv=5,                # k-fold cross-validation (k=5)
    n_jobs=-1,           
    verbose=2
)


# In[109]:


# Then fit the grid search to the validation data set
grid_search.fit(X_val, y_val)


# In[110]:


# Finally, check which parameters were tuned
print("Parameters tuned:", param_grid.keys())  # shows which ones you included
print("Best parameters found:", grid_search.best_params_)

# We see that learning rate was adjusted from .1 to .05, max_features was set to sqrt, min_samples split was adjusted from 2 to 5,
# and n_estimators was adjusted from 100 to 200


# In[111]:


# Create the final optimized model using the tuned hyperparameters:
final_model = GradientBoostingClassifier(learning_rate = .05, max_features = 'sqrt', n_estimators = 200, min_samples_split = 5, random_state=42)


# In[126]:


# Fit the model on the test data
final_model.fit(X_test, y_test)

# Predict on the test set
y_pred_test = final_model.predict(X_test)

# Generate classification report
report_test = classification_report(y_test, y_pred_test)

# Calculate AUC-ROC score
y_pred_proba_test = initial_model.predict_proba(X_test)[:, 1]
auc_roc_test = roc_auc_score(y_test, y_pred_proba_test)

# Calculate accuracy score
accuracy_test = accuracy_score(y_test, y_pred_test)

# Calculate confusion matrix
cm_test = confusion_matrix(y_test, y_pred_test)


# In[127]:


# Report results of optimized model
print(f"Classification Report:\n {report_test}")
print(f"AUC-ROC Score: {auc_roc_test}")
print(f"Accuracy: {accuracy_test: .4f}")
print(f"Confusion Matrix:\n {cm_test}")


# In[ ]:




