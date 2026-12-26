import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn import metrics

df = pd.read_csv("Social_Network_Ads.csv")
X = df[['Gender', 'Age']].values
Y = df[['EstimatedSalary']].values

X = preprocessing.StandardScaler().fit(X).transform(X)
X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.2 , random_state=4)



model = DecisionTreeClassifier()

model.fit(X_train, Y_train)

y_pred = model.predict(X_test)

print("Accuracy:", metrics.accuracy_score(Y_test, y_pred))
print(y_pred)

