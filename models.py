from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

def logisticRegression(X_train, y_train):

    model = LogisticRegression(max_iter = 1000, random_state = 20)
    model.fit(X_train, y_train)
    return model

def svm(X_train, y_train):

    model = SVC(kernel = "linear", random_state = 20)
    model.fit(X_train, y_train)
    return model

def knn(X_train, y_train, k = 5):

    model = KNeighborsClassifier(n_neighbors = k)
    model.fit(X_train, y_train)
    return model

def kmeans(X_train, n = 4):
    
    model = KMeans(n_clusters = n, random_state = 20, n_init = 15)
    model.fit(X_train)
    return model

def train_all(X_train, y_train):

    lr_model = logisticRegression(X_train, y_train)
    svm_model = svm(X_train, y_train)
    knn_model = knn(X_train, y_train)
    kmeans_model = kmeans(X_train)

    return {"lr_model": lr_model, "svm_model": svm_model, "knn_model": knn_model, "kmeans_model": kmeans_model}

def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average = "macro")
    return [accuracy, f1]

def evaluate_kmeans(model, X_train, X_test, y_train, y_test, n = 4):

    train_cluster = model.predict(X_train)
    test_cluster = model.predict(X_test)

    hmap = {}

    for i in range(n):
        temp = np.array(list(True if x == i else False for x in train_cluster))

        if temp.sum() == 0:
            hmap[i] = 0
            continue

        hmap[i] = np.bincount(np.array(y_train)[temp]).argmax()

    predictions = np.array(list(hmap[i] for i in test_cluster))

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average = "macro")

    return [accuracy, f1]

def evaluate_all(model_dict, X_train, X_test, y_train, y_test):

    ans = {}
    ans["Logistic Regression"] = evaluate(model_dict["lr_model"], X_test, y_test)
    ans["SVM"] = evaluate(model_dict["svm_model"], X_test, y_test)
    ans["KNN"] = evaluate(model_dict["knn_model"], X_test, y_test)
    ans["K-Means"] = evaluate_kmeans(model_dict["kmeans_model"], X_train, X_test, y_train, y_test)

    return ans



