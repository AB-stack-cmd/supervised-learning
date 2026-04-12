# 1. split
split -split(index=0, threshold=5, dataset=data)
output : 
LEFT:
[[2, 3, 0], [3, 2, 0]]

RIGHT:
[[8, 7, 1], [9, 6, 1]]

# 2. gini(groups)
gini([left, right])

left - label - [0,0] , p₀ = 1 → Gini = 0
RIGHT:
Labels = [1, 1]
p₁ = 1 → Gini = 0

# best split(data , n_features=1)

Best feature = X1
Best threshold = 5
Best impurity = 0

{
    'feature': 0,
    'threshold': 5,
    'score': 0.0,
    'groups': (
        [[2, 3, 0], [3, 2, 0]],
        [[8, 7, 1], [9, 6, 1]]
    )
}
# 4. build_tree()
tree = build_tree(data, max_depth=2, n_features=1)

# 5. predict tree
predict_tree(tree, [x1,x1 ])

# 6.bootstrap() randomness of data

# 7. train_forest()
forest = train_forest(data, n_trees=3)

# 8. predict_forest
predict_forest(forest, [8, 6])