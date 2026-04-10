"""Each leaf contains the value predict 0 or 1
    Data contains for the model with Features and output """
"a tree containes condition with each leaf (node) contains output 0 and 1 if condition meets paaas to leafs each tree have"

import random
from collections import Counter

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # leaf value

    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    # 🧠 Gini Impurity
    def gini(self, y):
        counts = Counter(y)
        impurity = 1
        for c in counts.values():
            prob = c / len(y)
            impurity -= prob ** 2
            print("impurity :",impurity)
        return impurity

    # 🔍 Best split
    def best_split(self, X, y):
        best_feature, best_thresh = None, None
        best_gain = -1

        parent_gini = self.gini(y)

        n_features = len(X[0])

        for f in range(n_features):
            values = sorted(set(row[f] for row in X))

            for thresh in values:
                left_y = [y[i] for i in range(len(X)) if X[i][f] <= thresh]
                right_y = [y[i] for i in range(len(X)) if X[i][f] > thresh]

                if len(left_y) == 0 or len(right_y) == 0:
                    continue

                gini_left = self.gini(left_y)
                gini_right = self.gini(right_y)

                weight_left = len(left_y) / len(y)
                weight_right = len(right_y) / len(y)

                gain = parent_gini - (weight_left * gini_left + weight_right * gini_right)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = f
                    best_thresh = thresh

        return best_feature, best_thresh

    # 🌳 Build tree
    def build(self, X, y, depth):
        if depth >= self.max_depth or len(set(y)) == 1 or len(X) < self.min_samples_split:
            return Node(value=Counter(y).most_common(1)[0][0])

        feature, thresh = self.best_split(X, y)

        if feature is None:
            return Node(value=Counter(y).most_common(1)[0][0])

        left_X, left_y, right_X, right_y = [], [], [], []

        for i in range(len(X)):
            if X[i][feature] <= thresh:
                left_X.append(X[i])
                left_y.append(y[i])
            else:
                right_X.append(X[i])
                right_y.append(y[i])

        left = self.build(left_X, left_y, depth + 1)
        right = self.build(right_X, right_y, depth + 1)

        return Node(feature, thresh, left, right)

    def fit(self, X, y):
        self.root = self.build(X, y, 0)

    # 🔮 Prediction
    def predict_one(self, x, node):
        if node.is_leaf():
            return node.value

        if x[node.feature] <= node.threshold:
            return self.predict_one(x, node.left)
        else:
            return self.predict_one(x, node.right)

    def predict(self, X):
        return [self.predict_one(x, self.root) for x in X]

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=5):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.trees = []

    # 🎲 Bootstrap sampling
    def bootstrap(self, X, y):
        n = len(X)
        X_sample, y_sample = [], []

        for _ in range(n):
            idx = random.randint(0, n - 1)
            X_sample.append(X[idx])
            y_sample.append(y[idx])

        return X_sample, y_sample

    # 🧠 Training
    def fit(self, X, y):
        self.trees = []

        for _ in range(self.n_estimators):
            tree = DecisionTree(max_depth=self.max_depth)

            X_sample, y_sample = self.bootstrap(X, y)

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    # 🔮 Prediction (Voting)
    def predict(self, X):
        final_preds = []

        for x in X:
            votes = [tree.predict_one(x, tree.root) for tree in self.trees]
            final_preds.append(Counter(votes).most_common(1)[0][0])

        return final_preds

X = [
    [25, 30000, 600, 1],
    [40, 80000, 750, 0],
    [35, 50000, 680, 2],
    [28, 20000, 580, 3],
    [50, 90000, 800, 0]
]

y = [0, 1, 1, 0, 1]

rf = RandomForest(n_estimators=5, max_depth=4)
rf.fit(X, y)

test = [[30, 40000, 650, 1]]
print(rf.predict(test))