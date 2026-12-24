#!/usr/bin/env python
# coding: utf-8

# ## using lstm approach

# ### data cleaning:since the dataset is highly imbalanced so we did undersampling of minority classes and fill empty values with median because of outliers we are using median imputation

# In[1]:


import pandas as pd
import numpy as np
from sklearn.utils import resample

# Load the dataset
data = pd.read_csv(r"C:\Users\kritheesh saravanan\Downloads\Dataset.csv (1)\Dataset.csv")

# Fill missing values with median
data.fillna(data.median(), inplace=True)

# Count original distribution of SepsisLabel
print("Original SepsisLabel Distribution:")
print(data['SepsisLabel'].value_counts())

# Separate majority (0) and minority (1) class
df_majority = data[data.SepsisLabel == 0]
df_minority = data[data.SepsisLabel == 1]

# Perform undersampling on the majority class
df_majority_downsampled = resample(df_majority,
                                   replace=False,         # Without replacement
                                   n_samples=len(df_minority),  # Match minority class size
                                   random_state=42)       # For reproducibility

# Combine balanced data
df_balanced = pd.concat([df_majority_downsampled, df_minority])

# Shuffle the dataset
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Print new balanced dataset shape and distribution
print("\nBalanced SepsisLabel Distribution:")
print(df_balanced['SepsisLabel'].value_counts())
print("\nFinal Balanced Dataset Shape:", df_balanced.shape)

# Display first few rows of the final dataset
print("\nFirst 5 rows of the balanced dataset:")
print(df_balanced.head())


# In[2]:


data=df_balanced


# In[3]:


data.shape


# In[4]:


# Impute missing values with median
data = data.fillna(data.median())


# ### normalizing the features and pre processing

# In[5]:


import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences


# In[6]:


# Normalize or standardize the clinical data
scaler = StandardScaler()
scaled_features = scaler.fit_transform(data.drop(columns=['SepsisLabel', 'Patient_ID', 'Hour']))


# In[7]:


# Add 'SepsisLabel' and 'Patient_ID' columns back to the scaled data
scaled_data = pd.DataFrame(scaled_features, columns=data.columns.drop(['SepsisLabel', 'Patient_ID', 'Hour']))
scaled_data['SepsisLabel'] = data['SepsisLabel'].values
scaled_data['Patient_ID'] = data['Patient_ID'].values
scaled_data['Hour'] = data['Hour'].values


# In[21]:


len(data.columns)


# ### Converts tabular data into sequential samples,Outer Loop: Processes each patient's data separately, Example: For a patient with 10 hourly records, this creates 5 sequences (positions 0-5, 1-6, 2-7, 3-8, 4-9) and do train test split

# In[8]:


# Reshape data into sequences (time windows)
def create_sequences(data, sequence_length=6):
    sequences = []
    labels = []
    patient_groups = data.groupby('Patient_ID')

    for patient_id, group in patient_groups:
        for i in range(0, len(group) - sequence_length + 1):
            seq = group.iloc[i:i + sequence_length].drop(columns=['SepsisLabel', 'Patient_ID']).values
            label = group.iloc[i + sequence_length - 1]['SepsisLabel']
            sequences.append(seq)
            labels.append(label)

    return np.array(sequences), np.array(labels)


# In[9]:


sequence_length = 6  # Number of time steps in each sequence
X, y = create_sequences(scaled_data, sequence_length=sequence_length)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[19]:


print("Number of features used for training:", X_test.shape[2])


# In[23]:


print("Columns used for training:", list(data.columns.drop(['SepsisLabel', 'Patient_ID', 'Hour'])))


# ### training the model we can also add few more hidden layers

# In[54]:


import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.models import Model


# In[55]:


# Define the model architecture
input_layer = Input(shape=(sequence_length, X_train.shape[2]))
lstm_layer = LSTM(64, return_sequences=True)(input_layer)
lstm_layer = Dropout(0.2)(lstm_layer)
lstm_layer = LSTM(32, return_sequences=False)(lstm_layer)  # Return only the last output

# Fully connected layers
dense_layer = Dense(32, activation='relu')(lstm_layer)
output_layer = Dense(1, activation='sigmoid')(dense_layer)  # Single output for classification

# Compile the model
model = Model(inputs=input_layer, outputs=output_layer)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()


# In[56]:


from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Define callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.0001)

# Train the model
history = model.fit(X_train, y_train,
                    validation_split=0.2,
                    epochs=10,
                    batch_size=32,
                    callbacks=[early_stopping, reduce_lr])


# ### save the model

# In[57]:


# Save the trained model to a file
model.save('sepsis_prediction.h5')


# ### accuracy and loss

# In[58]:


# Evaluate the model on the test set
test_loss, test_accuracy = model.evaluate(X_test, y_test, batch_size=32)

print(f'Test Loss: {test_loss}')
print(f'Test Accuracy: {test_accuracy}')


# In[59]:


from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Make predictions on the test set
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

# Calculate classification metrics
print(classification_report(y_test, y_pred))

# Calculate AUC-ROC score
auc_score = roc_auc_score(y_test, y_pred_probs)
print(f'AUC-ROC Score: {auc_score}')

# Display the confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f'Confusion Matrix:\n{cm}')


# ### testing

# In[60]:


import tensorflow as tf
model = tf.keras.models.load_model('sepsis_prediction.h5')


# In[65]:


import numpy as np  

# 1. Randomly select 5 indices from X_test  
np.random.seed(42)  # For reproducibility  
random_indices = np.random.choice(len(X_test), size=5, replace=False)  

# 2. Get corresponding X_test samples and y_test labels  
X_random = X_test[random_indices]  
y_true_random = y_test[random_indices]  

# 3. Predict probabilities and convert to binary (0/1)  
y_pred_probs_random = model.predict(X_random)  
y_pred_random = (y_pred_probs_random > 0.5).astype(int)  # Default threshold  

# 4. Print comparison  
print("Sample# | Actual (y_test) | Predicted (y_pred) | Probability")  
print("-" * 55)  
for i in range(5):  
    print(  
        f"{i+1:6} | {y_true_random[i]:14} | {y_pred_random[i][0]:15} | {y_pred_probs_random[i][0]:.4f}"  
    )  


# In[64]:


# Get indices of ALL sepsis cases in X_test  
sepsis_indices = np.where(y_test == 1)[0]  

# Randomly pick 5 sepsis cases (+ optional 5 non-sepsis for comparison)  
np.random.seed(42)  
sepsis_sample = np.random.choice(sepsis_indices, size=5, replace=False)  
X_sepsis = X_test[sepsis_sample]  
y_true_sepsis = y_test[sepsis_sample]  

# Predict  
y_pred_sepsis_probs = model.predict(X_sepsis)  
y_pred_sepsis = (y_pred_sepsis_probs > 0.5).astype(int)  

# Print results  
print("SEPSIS SAMPLES:")  
print("Sample# | Actual | Predicted | Probability")  
print("-" * 40)  
for i in range(5):  
    print(  
        f"{i+1:6} | {y_true_sepsis[i]:6} | {y_pred_sepsis[i][0]:9} | {y_pred_sepsis_probs[i][0]:.4f}"  
    )  


# In[67]:


# Get indices of ALL non-sepsis (label 0) cases in X_test
non_sepsis_indices = np.where(y_test == 0)[0]

# Select the first 5 non-sepsis cases
X_non_sepsis = X_test[non_sepsis_indices[:10]]
y_true_non_sepsis = y_test[non_sepsis_indices[:10]]

# Predict
y_pred_non_sepsis_probs = model.predict(X_non_sepsis)
y_pred_non_sepsis = (y_pred_non_sepsis_probs > 0.5).astype(int)

# Print results
print("NON-SEPSIS SAMPLES:")
print("Sample# | Actual | Predicted | Probability")
print("-" * 40)
for i in range(10):
    print(
        f"{i+1:6} | {y_true_non_sepsis[i]:6} | {y_pred_non_sepsis[i][0]:9} | {y_pred_non_sepsis_probs[i][0]:.4f}"
    )


# In[68]:


import matplotlib.pyplot as plt

# Assuming 'history' is the object returned by model.fit()
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()
plt.show()


# In[69]:


from sklearn.metrics import roc_curve, auc

# Get predicted probabilities for test set
y_pred_probs = model.predict(X_test).ravel()

# Compute ROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)

# Plot ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Random classifier line
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()


# ## ml approach

# ### same data cleaning approach

# In[70]:


import pandas as pd
import numpy as np
from sklearn.utils import resample

# Load the dataset
data = pd.read_csv(r"C:\Users\kritheesh saravanan\Downloads\Dataset.csv (1)\Dataset.csv")

# Fill missing values with median
data.fillna(data.median(), inplace=True)

# Count original distribution of SepsisLabel
print("Original SepsisLabel Distribution:")
print(data['SepsisLabel'].value_counts())

# Separate majority (0) and minority (1) class
df_majority = data[data.SepsisLabel == 0]
df_minority = data[data.SepsisLabel == 1]

# Perform undersampling on the majority class
df_majority_downsampled = resample(df_majority,
                                   replace=False,         # Without replacement
                                   n_samples=len(df_minority),  # Match minority class size
                                   random_state=42)       # For reproducibility

# Combine balanced data
df_balanced = pd.concat([df_majority_downsampled, df_minority])

# Shuffle the dataset
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Print new balanced dataset shape and distribution
print("\nBalanced SepsisLabel Distribution:")
print(df_balanced['SepsisLabel'].value_counts())
print("\nFinal Balanced Dataset Shape:", df_balanced.shape)

# Display first few rows of the final dataset
print("\nFirst 5 rows of the balanced dataset:")
print(df_balanced.head())


# In[71]:


# Use the same balanced dataset you created earlier
data_ml = df_balanced.copy()

# Standardize features (same as before)
scaler = StandardScaler()
features = data_ml.drop(columns=['SepsisLabel', 'Patient_ID', 'Hour'])
scaled_features = scaler.fit_transform(features)

# Create a flattened version for traditional ML
X_ml = pd.DataFrame(scaled_features, columns=features.columns)
y_ml = data_ml['SepsisLabel']

# Train-test split (stratified to maintain class balance)
from sklearn.model_selection import train_test_split
X_train_ml, X_test_ml, y_train_ml, y_test_ml = train_test_split(
    X_ml, y_ml, test_size=0.2, random_state=42, stratify=y_ml)


# ### using logistic regrssion since binary classification

# In[77]:


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

# Train model without class imbalance handling
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_ml, y_train_ml)

# Evaluate
y_pred_lr = lr.predict(X_test_ml)
y_proba_lr = lr.predict_proba(X_test_ml)[:, 1]

print("Logistic Regression Results:")
print(classification_report(y_test_ml, y_pred_lr))
print(f"AUC-ROC: {roc_auc_score(y_test_ml, y_proba_lr):.4f}")


# ### using xgboost

# In[73]:


from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Train vanilla XGBoost (no imbalance handling)
xgb = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
xgb.fit(X_train_ml, y_train_ml)

# Evaluate
y_pred_xgb = xgb.predict(X_test_ml)
y_proba_xgb = xgb.predict_proba(X_test_ml)[:, 1]

print("\nXGBoost Results (No Imbalance Handling):")
print(classification_report(y_test_ml, y_pred_xgb))
print(f"AUC-ROC: {roc_auc_score(y_test_ml, y_proba_xgb):.4f}")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test_ml, y_pred_xgb))


# ### since the accuracy of xgboost is higher than losigtic regression we are using grid serach to find the best hyper parameter for xgboost

# In[80]:


from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [3, 5, 7],          # Tree depth
    'learning_rate': [0.01, 0.1, 0.2], # Step size shrinkage
    'n_estimators': [100, 200],       # Number of trees
    'gamma': [0, 0.1, 0.2],          # Minimum loss reduction
    'subsample': [0.8, 1.0],         # Fraction of samples used per tree
    'colsample_bytree': [0.8, 1.0]   # Fraction of features used per tree
}
xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

# Using 3-fold CV and AUC-ROC as scoring metric
grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=3,
    verbose=2  # Shows progress
)
grid_search.fit(X_train_ml, y_train_ml)
best_xgb = grid_search.best_estimator_

# Predictions
y_pred = best_xgb.predict(X_test_ml)
y_proba = best_xgb.predict_proba(X_test_ml)[:, 1]


# In[81]:


# Metrics
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV AUC: {grid_search.best_score_:.4f}")
print("\nTest Set Performance:")
print(classification_report(y_test_ml, y_pred))
print(f"Test AUC: {roc_auc_score(y_test_ml, y_proba):.4f}")


# In[82]:


import matplotlib.pyplot as plt


plt.figure(figsize=(10, 6))
sorted_idx = best_xgb.feature_importances_.argsort()
plt.barh(X_train_ml.columns[sorted_idx][-20:], 
         best_xgb.feature_importances_[sorted_idx][-20:])
plt.title("Top 20 Important Features (Optimized XGBoost)")
plt.show()


# ### before hyperparameter tuning

# In[78]:


from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Simplified XGBoost classifier (removed deprecated parameter)
xgb = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

# Train model
xgb.fit(X_train_ml, y_train_ml)

# Evaluate
y_pred_xgb = xgb.predict(X_test_ml)
y_proba_xgb = xgb.predict_proba(X_test_ml)[:, 1]

print("\nXGBoost Results:")
print(classification_report(y_test_ml, y_pred_xgb))
print(f"AUC-ROC: {roc_auc_score(y_test_ml, y_proba_xgb):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test_ml, y_pred_xgb))


# In[ ]:




