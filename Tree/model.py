# [X1, X2, Y]
data = [
    [2, 3, 0],
    [3, 2, 0],
    [8, 7, 1],
    [9, 6, 1]
]

# min sample splits : min samples shoul eb split
class DecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def split(self, dataset, feature, threshold):
        left, right = [], []
        for row in dataset:
            # condition for split
            if row[feature] <= threshold:
                left.append(row)
            else:
                right.append(row)
        return left, right
    
    def gini(self,groups):
        total = sum(len(g) for g in groups)
        impuirty =0

        for group in groups :
            size = len(group)
            if size == 0:
                continue

    def best_split(self,dataset):
        best = {"score": float("inf")}
        n_features = len(dataset[0]) - 1 # features only from the data

        print("\n🔍 Searching best split...")

        