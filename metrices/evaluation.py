

from sklearn.metrics import (accuracy_score, recall_score, f1_score, precision_score)

def classification_metrices(y_pred, y_test):
    accuracy = accuracy_score(y_pred, y_test)
    recall = recall_score(y_pred, y_test)
    f1Score = f1_score(y_pred, y_test)
    precision = precision_score(y_pred, y_test)

    return {
        "accuracy": accuracy,
        "recall": recall,
        "f1Score": f1Score,
        'precision': precision 
    }
