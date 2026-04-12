def gini(groups):
    total = sum(len(g) for g in groups)
    impurity = 0.0