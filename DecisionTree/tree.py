import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Optional, Tuple, List


# -----------------------------
# Tree Node
# -----------------------------
@dataclass
class Node:
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["Node"] = None
    right: Optional["Node"] = None
    # leaf fields
    prediction: Optional[int] = None
    class_counts: Optional[Counter] = None
    impurity: float = 0.0
    n_samples: int = 0

    def is_leaf(self):
        return self.feature is None


# -----------------------------
# Decision Tree (CART - Gini)
# -----------------------------
class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: Optional[int] = None,  # for RF-style feature subsampling
        ccp_alpha: float = 0.0,  # cost-complexity pruning strength
        random_state: Optional[int] = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = max(2, min_samples_split)
        self.min_samples_leaf = max(1, min_samples_leaf)
        self.min_impurity_decrease = max(0.0, min_impurity_decrease)
        self.max_features = max_features
        self.ccp_alpha = max(0.0, ccp_alpha)
        self.random_state = random_state

        self.n_features_ = None
        self.n_classes_ = None
        self.classes_ = None
        self.root_: Optional[Node] = None

        if random_state is not None:
            random.seed(random_state)

    # ---------- Public API ----------
    def fit(self, X: List[List[float]], y: List[int]):
        assert len(X) == len(y) and len(X) > 0, "Invalid data"

        self.n_features_ = len(X[0])
        self.classes_ = sorted(set(y))
        self.n_classes_ = len(self.classes_)

        data = [(X[i], y[i]) for i in range(len(y))]
        self.root_ = self._build_tree(data, depth=0)

        if self.ccp_alpha > 0.0:
            self._prune(self.root_)

        return self

    def predict(self, X: List[List[float]]) -> List[int]:
        return [self._predict_one(x, self.root_) for x in X]

    # ---------- Core Math ----------
    def _gini_from_counts(self, counts: Counter) -> float:
        total = sum(counts.values())
        if total == 0:
            return 0.0
        s = 0.0
        for c in counts.values():
            p = c / total
            s += p * p
        return 1.0 - s

    def _gini(self, labels: List[int]) -> float:
        return self._gini_from_counts(Counter(labels))

    # ---------- Split Search (optimized) ----------
    def _best_split(self, data: List[Tuple[List[float], int]]):
        n = len(data)
        if n < self.min_samples_split:
            return None, None, 0.0

        parent_counts = Counter([y for _, y in data])
        parent_impurity = self._gini_from_counts(parent_counts)

        best_feature, best_thresh = None, None
        best_gain = 0.0

        features = list(range(self.n_features_))
        if self.max_features is not None:
            k = min(self.max_features, self.n_features_)
            features = random.sample(features, k)

        for f in features:
            # sort by feature f
            sorted_data = sorted(data, key=lambda t: t[0][f])
            Xf = [t[0][f] for t in sorted_data]
            y_sorted = [t[1] for t in sorted_data]

            # prefix counts for left; start empty
            left_counts = Counter()
            right_counts = Counter(y_sorted)

            for i in range(0, n - 1):
                yi = y_sorted[i]
                left_counts[yi] += 1
                right_counts[yi] -= 1
                if right_counts[yi] == 0:
                    del right_counts[yi]

                # skip identical feature values (no valid threshold between them)
                if Xf[i] == Xf[i + 1]:
                    continue

                left_n = i + 1
                right_n = n - left_n

                # enforce min_samples_leaf
                if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                    continue

                # candidate threshold: midpoint
                thresh = 0.5 * (Xf[i] + Xf[i + 1])

                g_left = self._gini_from_counts(left_counts)
                g_right = self._gini_from_counts(right_counts)

                weighted = (left_n / n) * g_left + (right_n / n) * g_right
                gain = parent_impurity - weighted

                if gain > best_gain and gain >= self.min_impurity_decrease:
                    best_gain = gain
                    best_feature = f
                    best_thresh = thresh

        return best_feature, best_thresh, best_gain

    # ---------- Tree Building ----------
    def _build_tree(self, data, depth: int) -> Node:
        labels = [y for _, y in data]
        counts = Counter(labels)
        impurity = self._gini_from_counts(counts)
        n_samples = len(labels)

        # stopping conditions
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self.min_samples_split
            or impurity == 0.0
        ):
            return Node(
                prediction=self._majority_class(counts),
                class_counts=counts,
                impurity=impurity,
                n_samples=n_samples,
            )

        feature, thresh, gain = self._best_split(data)

        if feature is None:
            return Node(
                prediction=self._majority_class(counts),
                class_counts=counts,
                impurity=impurity,
                n_samples=n_samples,
            )

        left_data, right_data = self._split(data, feature, thresh)

        # safety (can happen due to constraints)
        if len(left_data) == 0 or len(right_data) == 0:
            return Node(
                prediction=self._majority_class(counts),
                class_counts=counts,
                impurity=impurity,
                n_samples=n_samples,
            )

        left_node = self._build_tree(left_data, depth + 1)
        right_node = self._build_tree(right_data, depth + 1)

        return Node(
            feature=feature,
            threshold=thresh,
            left=left_node,
            right=right_node,
            class_counts=counts,
            impurity=impurity,
            n_samples=n_samples,
        )

    def _split(self, data, feature, thresh):
        left, right = [], []
        for x, y in data:
            if x[feature] <= thresh:
                left.append((x, y))
            else:
                right.append((x, y))
        return left, right

    def _majority_class(self, counts: Counter) -> int:
        # deterministic tie-break by class order
        best = None
        best_c = -1
        for cls in self.classes_:
            c = counts.get(cls, 0)
            if c > best_c:
                best_c = c
                best = cls
        return best

    # ---------- Prediction ----------
    def _predict_one(self, x, node: Node):
        while not node.is_leaf():
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prediction

    # ---------- Cost-Complexity Pruning ----------
    # Replace subtrees with leaves if it reduces:
    # R_alpha(T) = R(T) + alpha * |T_leaves|
    def _subtree_stats(self, node: Node):
        """
        Returns:
        - error_subtree: sum of leaf errors under this node
        - leaves: number of leaves in subtree
        """
        if node.is_leaf():
            # misclassification error at leaf = n_samples - max_class_count
            leaf_error = node.n_samples - max(node.class_counts.values())
            return leaf_error, 1

        left_err, left_leaves = self._subtree_stats(node.left)
        right_err, right_leaves = self._subtree_stats(node.right)
        return left_err + right_err, left_leaves + right_leaves

    def _prune(self, node: Node):
        if node.is_leaf():
            return

        # post-order prune
        self._prune(node.left)
        self._prune(node.right)

        # compute subtree vs leaf replacement cost
        subtree_error, subtree_leaves = self._subtree_stats(node)

        leaf_error = node.n_samples - max(node.class_counts.values())
        leaf_leaves = 1

        # cost-complexity
        cost_subtree = subtree_error + self.ccp_alpha * subtree_leaves
        cost_leaf = leaf_error + self.ccp_alpha * leaf_leaves

        # if replacing improves or equals cost, prune
        if cost_leaf <= cost_subtree:
            node.feature = None
            node.threshold = None
            node.left = None
            node.right = None
            node.prediction = self._majority_class(node.class_counts)


# Features: [Age, Income, CreditScore, ExistingLoans]
# Labels: 1 = Approve, 0 = Reject
X = [
    [25, 30000, 600, 1],
    [40, 80000, 750, 0],
    [35, 50000, 680, 2],
    [28, 20000, 580, 3],
    [50, 90000, 800, 0],
    [23, 25000, 610, 1],
]

y = [0, 1, 1, 0, 1, 0]

clf = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=2,
    min_samples_leaf=1,
    min_impurity_decrease=1e-7,
    max_features=None,
    ccp_alpha=0.001,
    random_state=42,
)

clf.fit(X, y)

preds = clf.predict([
    [30, 40000, 650, 1],  # ?
    [45, 70000, 720, 0],  # ?
])

print(preds)