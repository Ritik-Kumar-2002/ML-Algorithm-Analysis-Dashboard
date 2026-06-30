
from sklearn.linear_model import LogisticRegression

def train_logisticRegression_model(x_train, y_train, C):
    print('logistic regresssion call')
    print('C value', C)

    model = LogisticRegression()
    model.fit(x_train, y_train)
    return model