import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

df=pd.read_csv("processed_data.csv")

x=df.drop("label",axis=1)
y=df["label"]

le=LabelEncoder()
y=le.fit_transform(y)

x=pd.get_dummies(x)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

models={
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "XGBoost":XGBClassifier(eval_metric='mlogloss')
}

results={}

for name,model in models.items():
  model.fit(x_train,y_train)
  y_pred=model.predict(x_test)
  acc=accuracy_score(y_test,y_pred)
  results[name]=acc
  print(f"{name}:{acc:.4f}")

best_model=max(results,key=results.get)
print(f"Best Model: {best_model}")

import pickle
model=models[best_model]
model.fit(x_train,y_train)

pickle.dump(model,open("model.pkl","wb"))
pickle.dump(x.columns, open("columns.pkl", "wb"))
pickle.dump(le,open("label_encode.pkl","wb"))

print("saved")