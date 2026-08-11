import pandas as pd
data = pd.read_csv(IBM Data.csv")
data.head()

x = data.drop('Attrition', axis=1)
y = data['Attrition']

# One Hot Encoding
x = pd.get_dummies(x)
x.columns

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import average_precision_score

rfc = RandomForestClassifier()
rfc.fit(x_train, y_train)

y_pred = rfc.predict(x_test)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

print("Model Training Accuracy:", rfc.score(x_train, y_train))
print("Model Prediction Accuracy:", rfc.score(x_test, y_test))

cr = classification_report(y_test, y_pred)
print(cr)

rfc_probs = rfc.predict_proba(x_test)[:, 1]
print(rfc_probs)

apc = average_precision_score(y_test, rfc_probs, pos_label='Yes')
print("Average Precision Score: ", apc)

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

fpr, tpr, thresholds = roc_curve(y_test, rfc_probs, pos_label='Yes')
roc_auc = roc_auc_score(y_test, rfc_probs)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, lw=2, label=f'Random Forest (AUC = {roc_auc:.2f})')
plt.plot([0,1], [0,1], color='grey', lw=1, linestyle='--') # Diagonal Line

plt.title('ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid()
plt.show()

import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import average_precision_score

x = data.drop(['Attrition'], axis=1)
y = data['Attrition']

x = pd.get_dummies(x)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=20, random_state=42)

model = DecisionTreeClassifier()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("Predicted Attrition:", y_pred)
print("Actual Attrition:", y_test)

cm = confusion_matrix(y_pred, y_test)
print(cm)

cr = classification_report(y_pred, y_test)
print(cr)

print(f"Training Accuracy:", model.score(x_train, y_train))
print(f"Prediciton Accuracy:", model.score(x_test, y_test))

dtc_probs = model.predict_proba(x_test)[:, 1]
print(dtc_probs)

apc = average_precision_score(y_test, dtc_probs, pos_label='Yes')
print(apc)

from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, threshold = roc_curve(y_test, dtc_probs, pos_label='Yes')
roc_auc = roc_auc_score(y_test, dtc_probs)

import matplotlib.pyplot as plt

plt.plot(fpr, tpr, lw=2, label=f"RandomForest AUC(auc_score:.2f)")
plt.plot([0,1], [0,1], color='grey', lw='1', linestyle='--')

plt.title("ROC Curve")
plt.xlabel("False Postive Rate")
plt.ylabel("True Positive Rate")
plt.legend("lowerright")
plt.grid()
plt.show()

