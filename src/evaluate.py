
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
def metrics(y,p):
    return {
        'accuracy':accuracy_score(y,p),
        'precision':precision_score(y,p),
        'recall':recall_score(y,p),
        'f1':f1_score(y,p)
    }
