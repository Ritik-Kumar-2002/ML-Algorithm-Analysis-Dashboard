
from sklearn.neighbors import KNeighborsClassifier

def train_KNN_model( x_train, y_train, neighbor):
    model = KNeighborsClassifier(n_neighbors=neighbor)
    model.fit(x_train, y_train)
    
    return model