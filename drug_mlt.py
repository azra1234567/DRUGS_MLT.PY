import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import sklearn.tree as tree
import matplotlib.pyplot as plt

df = pd.read_csv('drug200.csv') # Changed path assuming file is in current directory
df.head()

X = df[['Age','Gender','BP','Cholesterol','Na_to_K']] # Corrected 'cholestrol' to 'Cholesterol'
X[0:5]
X=pd.get_dummies(X)
X.head()

Y=df['Drug'] # Changed 'Drug' to a string literal
Y[0:5]

from sklearn.model_selection import train_test_split
X_trainset, X_testset, y_trainset, y_testset = train_test_split(X, Y, test_size=0.3, random_state=3)

drugTree = DecisionTreeClassifier(criterion='entropy', max_depth = 4) # Changed 'entropy' to a string literal
drugTree
drugTree.fit(X_trainset,y_trainset)

predTree = drugTree.predict(X_testset)
print ("Prediction on test set: ", predTree [0:5])
print ("Actual values in test set: ", y_testset [0:5])

from sklearn import metrics
print("DecisionTrees Accuracy: ", metrics.accuracy_score(y_testset, predTree)) # Corrected undefined variables

tree.plot_tree(drugTree)
plt.show()