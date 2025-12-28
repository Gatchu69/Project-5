import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("customer_data.csv")

df.head()

df.shape
df.info()
df.describe()

df.isna().sum()

df['Churned'].value_counts(normalize=True)

num_cols = df.select_dtypes(include=np.number).columns

df[num_cols].hist(figsize=(16,12))
plt.show()

plt.figure(figsize=(12,8))
sns.heatmap(df[num_cols].corr(), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.show()

df[num_cols].corr()['Churned'].abs().sort_values(ascending=False)[1:6]

cat_cols = ['Gender', 'Education', 'Membership_Type', 'Payment_Method']

for col in cat_cols:
    sns.countplot(data=df, x=col, hue='Churned')
    plt.xticks(rotation=45)
    plt.show()


df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df = df.drop(columns=['Customer_ID', 'Churn_Risk_Score'])
df = pd.get_dummies(df, drop_first=True)

X = df.drop('Churned', axis=1)
y = df['Churned']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# TASK 2
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


lr = LogisticRegression(class_weight='balanced', random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print(classification_report(y_test, y_pred_lr))


dt = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
print(classification_report(y_test, y_pred_dt))

rf = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(classification_report(y_test, y_pred_rf))

svm = SVC(probability=True, class_weight='balanced', random_state=42)
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)
print(classification_report(y_test, y_pred_svm))

models = {
    "Logistic Regression": lr,
    "Decision Tree": dt,
    "Random Forest": rf,
    "SVM": svm
}

results = []

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:,1]
    results.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })

pd.DataFrame(results)

importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).head(10).plot(kind='barh')
plt.title("Top 10 Churn Drivers")
plt.show()

""" used customer information like shopping activity, engagement, and satisfaction.
 Different machine learning models were tested, such as Logistic Regression, Decision Tree,
Support Vector Machine, and Random Forest.
 The Random Forest model worked the best and helped identify customers who may leave.
 The results show that customers with low satisfaction, low activity, and a long time since their last purchase are more likely to churn.
Customers with basic memberships leave more often than premium users.
  This shows that churn can be predicted, and the company can take action early to keep customers."""