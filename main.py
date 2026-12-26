import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier




df = pd.read_csv("Social_Network_Ads.csv")
X = df[['Gender', 'Age' , 'EstimatedSalary']]
Y = df[['Purchased']]

X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.2 , random_state=4)




encoder = LabelEncoder()

X_train["Gender"] = encoder.fit_transform(X_train["Gender"])
X_test["Gender"] = encoder.transform(X_test["Gender"])

model = DecisionTreeClassifier(
    criterion="gini",
    random_state=4
)



model.fit(X_train, Y_train)

y_pred = model.predict(X_test)

print("Accuracy:", metrics.accuracy_score(Y_test, y_pred))
print(y_pred)

