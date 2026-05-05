from sklearn.decomposition import TruncatedSVD, PCA
import numpy as np

def trunc(X_train, X_test, n = 100):

    tsvd = TruncatedSVD(n_components = n, random_state = 20)
    X_train_red = tsvd.fit_transform(X_train)
    X_test_red = tsvd.transform(X_test)

    return X_train_red, X_test_red, tsvd

def bert_pca(X_train, X_test, n = 100):

    pca = PCA(n_components = n, random_state = 20)
    X_train_red = pca.fit_transform(X_train)
    X_test_red = pca.transform(X_test)

    return X_train_red, X_test_red, pca



