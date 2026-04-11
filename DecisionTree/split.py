"""split function used as a condition statement in tree which deteemined
    as when colums data meets the conditon outcome goes to left or right on the condition"""

"""
index : value of the column contained
thershold : condition that node contains
dataset : set of data
"""

def split(index ,threshold,dataset):
    left , right = [],[]
    for rows in dataset:
        if rows[index] <= threshold:
            left.append(rows[index])
        else:
            right.append(rows[index])
    
    return left , right
