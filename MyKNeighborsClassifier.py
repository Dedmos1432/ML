import numpy as np



class MyKNeighborsClassifier:

    def __init__(self,n_neighbors=5, metric="euclidean"):
        if (n_neighbors < 0):
            raise ValueError("n_neighbors cannot be negative")
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None
        self.classes_ = None
        self.metric = metric


    def _calculate_distance(self,x):
        if(self.metric not in ["euclidean","manhattan"]):
            raise ValueError("metric must be either 'euclidean' or 'manhattan'")

        return  np.linalg.norm(self.X_train - x, axis=0)


    def fit(self, X,y):
        self.X_train = np.asarray(X, dtype=float).copy()
        self.y_train = np.asarray(y).copy()
        self.classes_ = np.unique(self.y_train)
        if(self.n_neighbors > self.X_train.shape[0] and self.X_train.shape[0] != self.y_train.size):
            raise ValueError

        return self

    def _get_neighbors(self,x):
        if(self.metric == "euclidean"):
            distances = np.linalg.norm(self.X_train - x, axis=1)
        else:
            distances =  self._calculate_distance(x)
        indices = distances.argsort()[:self.n_neighbors]

        return indices

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)

        probabilities = []

        for x in X:
            indices = self._get_neighbors(x)
            labels = self.y_train[indices]
            props = (
                labels.reshape(-1,1) == self.classes_
            ).mean(axis=0)

            probabilities.append(props)
        return np.array(probabilities)

    def predict(self, X):
        if(self.X_train is None and self.y_train is None):
            raise ValueError("You must fit before predict")
        probabilities = self.predict_proba(X)

        indices = np.argmax(probabilities, axis=1)

        return self.classes_[indices]

    def score(self, X, y):

        predict = self.predict(X)

        return (predict == y).mean()

class MyKNeighborsRegressor:

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None



    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float).copy()
        self.y_train = np.asarray(y).copy()
        return self



    def _get_neighbors(self, x):
        distances = np.linalg.norm(self.X_train - x, axis=1)
        indices = distances.argsort()[:self.n_neighbors]
        neighbors = self.y_train[indices]
        return neighbors


    def predict(self, X):
        predictions = []
        X = np.asarray(X, dtype=float)
        for x in X:
            neighbors = self._get_neighbors(x)
            prediction = neighbors.mean()
            predictions.append(prediction)
        return np.array(predictions)






