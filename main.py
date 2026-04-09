# =====================
# supervised learning  
# load data and train with data x,y
# train with with prediction
#
# =====================

import numpy as np

# Traing data as x,y
# x = features input data
# y = labels

x = np.array([1,2,3,4,5]) # features relate to y
y = np.array([2,3,4,5,6]) # label relate to x
n =len(x)

w = 0 # determines how the data set relate and effects each other based on data 
# the output depends on w  given ex-  hour of study depends on marks
b = 0  # changes based on learning or baseline value before staring

# larning rate
learning_rate = 0.1
epochs = 1000 # train the data with 1000 times to learn

# train the data
for _ in range(epochs):
    for i in range(n):
        print(i)
        y_predic = w*x[i]+b
        error = y[i] - y_predic
        print(f"y pre - {y_predic}\n err - {error}")

        w = w + learning_rate * error * x[i]
        b = b + learning_rate * error

        print(f'w - {w}')
        print(f"b - {b}")
        # print(_)

user = int(input("Enter query : "))

predction = w * user + b
print(predction)