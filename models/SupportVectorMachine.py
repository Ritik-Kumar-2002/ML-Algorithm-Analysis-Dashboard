
from sklearn.svm import SVC

def train_SVM_model(x_train, y_train, C):
    model = SVC(C=C)
    model.fit(x_train, y_train)
    return model