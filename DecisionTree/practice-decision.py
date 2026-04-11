import random
from collections import Counter

# Dataset
data = [
    [2, 3, 0],
    [3, 2, 0],
    [8, 7, 1],
    [9, 6, 1]
]
#x1,x2,Y
s = [group for group in data]
s2 = sum((len(arr) for arr in data))
s = len(s)
s = sum(s)
# print(s2)
def gini(groups):
    total = sum(len(group) for group in groups)
    gini = 0.0

    for group in groups:
        size = len(group)
        if size == 0:
            continue

        labels = [row[-1] for row in group]
        counts = Counter(labels)

        score = 0
        for c in counts.values():
            p = c / size
            score += p * p

        gini += (1 - score) * (size / total)

    return gini

gini(data)