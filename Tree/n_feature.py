from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# 1. Load data (4 features)
iris = load_iris()
print(iris)
X, y = iris.data, iris.target

# 2. Train the tree
clf = DecisionTreeClassifier()
clf.fit(X, y)

# 3. Check n_features_in_
print(clf.n_features_in_)  
# Output: 4
