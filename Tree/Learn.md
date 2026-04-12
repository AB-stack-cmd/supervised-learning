
# Entropy and Gini impurity

Both used to figure out Entropy in data or Impurities on data

if more knowledge of output such as 80% yes 20% no less Entropy

else Vice versa

Information gain : Ep - ws * Ec



# Hyper pareameters of decision tree and random forest

.max_depth : defines the maximum number of levels in trees 
.min_samples_split : No. of samples a node must have
.min_samples_lead : minimun number of sampes required to be at a leaf node
.criterion : the function use to measured the quality of split

. Best split is choosen by when entropy or gini is 0

# Diagram of decision tree

                           ┌──────────────────────────────┐
                           │          ROOT NODE           │
                           │   Condition: X1 ≤ 5 ?        │
                           │                              │
                           │   Gini = 1 - (p0² + p1²)     │
                           │   = 1 - (0.5² + 0.5²)        │
                           │   = 0.5                      │
                           └─────────────┬────────────────┘
                                         │
                    ┌────────────────────┴────────────────────┐
                    │                                         │
             YES (True)                                NO (False)
              X1 ≤ 5                                   X1 > 5
                    │                                         │
        ┌──────────────────────┐               ┌──────────────────────┐
        │      LEFT NODE       │               │      RIGHT NODE      │
        │ Data: (2,3),(3,2)    │               │ Data: (8,7),(9,6)    │
        │ Class: {0:2, 1:0}    │               │ Class: {0:0, 1:2}    │
        │                      │               │                      │
        │ Gini = 1 - (1²+0²)   │               │ Gini = 1 - (0²+1²)   │
        │      = 0             │               │      = 0             │
        └──────────┬───────────┘               └──────────┬───────────┘
                   │                                      │
                   ▼                                      ▼
          ┌──────────────────┐                  ┌──────────────────┐
          │    LEAF NODE     │                  │    LEAF NODE     │
          │  Prediction = 0  │                  │  Prediction = 1  │
          │                  │                  │                  │
          │ Rule:            │                  │ Rule:            │
          │ if X1 ≤ 5 → 0    │                  │ if X1 > 5 → 1    │
          └──────────────────┘                  └──────────────────┘


# on tree spit decides on the probability of output

# Random forest

Bunch of decision trees determined the output in true and false

Mulitple tree with different condition to train differently

* Tree 1

                [ROOT]
             X1 ≤ 5 ?
             Gini = 0.44
              /     \
           YES       NO
          /           \
     [LEAF]         [LEAF]
      Y=0            Y=1

* Tree 2

                [ROOT]
             X2 ≤ 4 ?
             Gini = 0.44
              /     \
           YES       NO
          /           \
     [LEAF]         [LEAF]
      Y=0            Y=1

* Tree 3

                [ROOT]
             X1 ≤ 6 ?
             Gini = 0.44
              /     \
           YES       NO
          /           \
     [LEAF]         [LEAF]
      Y=0            Y=1



* Full random forest

                INPUT (X1, X2)
                       │
        ┌──────────────┼──────────────┐
        │              │              │
     TREE 1         TREE 2         TREE 3
        │              │              │
     Predict 0      Predict 1      Predict 1
        │              │              │
        └───────┬──────┴──────┬──────┘
                │             │
            VOTING (MODE)
                │
            FINAL OUTPUT = 1



   # Layer
   data -> split -> Gini -> Best split -> Tree -> forest -> Prediction