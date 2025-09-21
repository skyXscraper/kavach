# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
# from xgboost import XGBClassifier

# # -------------------------
# # 1. Load your dataset
# # -------------------------
# # Example: replace with your actual CSV file
# df = pd.read_csv("rockfall_dataset.csv")

# # -------------------------
# # 2. Prepare Features (X) and Target (y)
# # -------------------------
# # Drop identifiers and timestamp (not useful for prediction)
# X = df.drop(columns=["timestamp", "location_id", "rockfall_occurred"])
# y = df["rockfall_occurred"]

# # -------------------------
# # 3. Train-Test Split
# # -------------------------
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # -------------------------
# # 4. Train XGBoost Classifier
# # -------------------------
# model = XGBClassifier(
#     n_estimators=300,       # number of trees
#     learning_rate=0.05,     # smaller LR with more trees
#     max_depth=5,            # tree depth
#     subsample=0.8,          # row sampling
#     colsample_bytree=0.8,   # feature sampling
#     random_state=42,
#     use_label_encoder=False,
#     eval_metric="logloss"
# )

# model.fit(X_train, y_train)

# # -------------------------
# # 5. Evaluation
# # -------------------------
# y_pred = model.predict(X_test)
# y_prob = model.predict_proba(X_test)[:,1]

# print("Classification Report:\n", classification_report(y_test, y_pred))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
# print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# # -------------------------
# # 6. Feature Importance
# # -------------------------
# import matplotlib.pyplot as plt
# import xgboost as xgb

# xgb.plot_importance(model, importance_type="gain", max_num_features=15)
# plt.show()





###############################################################################################################################################3


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
from sklearn.utils import resample
import joblib 


df = pd.read_csv("synthetic_rockfall_data_final.csv")

X = df.drop(columns=["rockfall_occurred", "zone_id", "timestamp"], errors="ignore")
y = df["rockfall_occurred"]


data = pd.concat([X, y], axis=1)


minority = data[data.rockfall_occurred == 1]
majority = data[data.rockfall_occurred == 0]

print("Before balancing:", len(minority), "positives,", len(majority), "negatives")

#Undersample majority class
majority_downsampled = resample(
    majority,
    replace=False,     
    n_samples=len(minority) * 3,  
)

#Oversample minority class 
minority_upsampled = resample(
    minority,
    replace=True,      
    n_samples=len(minority) * 3,  
    random_state=42
)

# Combine back
balanced = pd.concat([majority_downsampled, minority_upsampled])
X_bal = balanced.drop(columns=["rockfall_occurred"])
y_bal = balanced["rockfall_occurred"]

print("After balancing:", y_bal.value_counts().to_dict())

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_bal, y_bal, test_size=0.1, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.12, stratify=y_train_full, random_state=42
)


model = XGBClassifier(
    n_estimators=1500,
    learning_rate=0.01,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)
print("model training started")

model.fit(X_train, y_train,eval_set=[(X_val, y_val)] )

print("finished!!")
# ---------------------------
# Evaluate
# ---------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

joblib.dump(model, "model.pkl")

# print(classification_report(y_test, y_pred))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
# print("Accuracy score:\n", accuracy_score(y_test, y_pred))
# print("ROC-AUC:", roc_auc_score(y_test, y_prob))
# print("prob:", model.predict_proba(X_test)[1,1])
