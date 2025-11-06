import numpy as np
from collections import Counter


def euclidean_distance(x1, x2):
    """Calculate Euclidean distance between two points."""
    return np.sqrt(np.sum((x1 - x2) ** 2))


def manhattan_distance(x1, x2):
    """Calculate Manhattan distance between two points."""
    return np.sum(np.abs(x1 - x2))


def minkowski_distance(x1, x2, p=3):
    """Calculate Minkowski distance between two points."""
    return np.power(np.sum(np.abs(x1 - x2) ** p), 1/p)


def accuracy_score(y_true, y_pred):
    """Calculate accuracy score."""
    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred, average='binary'):
    """Calculate precision score."""
    classes = np.unique(y_true)
    
    if average == 'binary' and len(classes) == 2:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0
    else:
        precisions = []
        for c in classes:
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        return np.mean(precisions)


def recall_score(y_true, y_pred, average='binary'):
    """Calculate recall score."""
    classes = np.unique(y_true)
    
    if average == 'binary' and len(classes) == 2:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    else:
        recalls = []
        for c in classes:
            tp = np.sum((y_true == c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))
            recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        return np.mean(recalls)


def f1_score(y_true, y_pred, average='binary'):
    """Calculate F1 score."""
    precision = precision_score(y_true, y_pred, average)
    recall = recall_score(y_true, y_pred, average)
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0


def confusion_matrix(y_true, y_pred):
    """Calculate confusion matrix."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    
    for i, true_class in enumerate(classes):
        for j, pred_class in enumerate(classes):
            matrix[i, j] = np.sum((y_true == true_class) & (y_pred == pred_class))
    
    return matrix


def mean_squared_error(y_true, y_pred):
    """Calculate mean squared error."""
    return np.mean((y_true - y_pred) ** 2)


def mean_absolute_error(y_true, y_pred):
    """Calculate mean absolute error."""
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    """Calculate R² score."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


class KNNClassifier:
    """
    K-Nearest Neighbors Classifier from scratch.
    """
    
    def __init__(self, n_neighbors=5, metric='euclidean', weights='uniform', p=2):
        """
        n_neighbors: number of neighbors to use
        metric: distance metric ('euclidean', 'manhattan', 'minkowski')
        weights: weight function ('uniform' or 'distance')
        p: power parameter for Minkowski distance
        """
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.p = p
        self.X_train = None
        self.y_train = None
        self.n_classes_ = None
    
    def fit(self, X, y):
        """
        Fit the KNN classifier by storing the training data.
        """
        self.X_train = np.array(X)
        self.y_train = np.array(y).flatten()
        self.n_classes_ = len(np.unique(self.y_train))
        return self
    
    def _calculate_distance(self, x1, x2):
        """Calculate distance between two points based on the metric."""
        if self.metric == 'euclidean':
            return euclidean_distance(x1, x2)
        elif self.metric == 'manhattan':
            return manhattan_distance(x1, x2)
        elif self.metric == 'minkowski':
            return minkowski_distance(x1, x2, self.p)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
    
    def _get_neighbors(self, x):
        """Get k nearest neighbors for a single sample."""
        distances = []
        for i, x_train in enumerate(self.X_train):
            dist = self._calculate_distance(x, x_train)
            distances.append((dist, i))
        
        distances.sort(key=lambda x: x[0])
        
        k_nearest = distances[:self.n_neighbors]
        return k_nearest
    
    def _predict_single(self, x):
        """Predict class for a single sample."""
        k_nearest = self._get_neighbors(x)
        
        if self.weights == 'uniform':
            k_nearest_labels = [self.y_train[i] for _, i in k_nearest]
            most_common = Counter(k_nearest_labels).most_common(1)
            return most_common[0][0]
        else:
            label_weights = {}
            for dist, idx in k_nearest:
                label = self.y_train[idx]
                weight = 1 / (dist + 1e-10)
                if label in label_weights:
                    label_weights[label] += weight
                else:
                    label_weights[label] = weight
            
            return max(label_weights, key=label_weights.get)
    
    def predict(self, X):
        """Predict class labels for samples in X."""
        X = np.array(X)
        predictions = [self._predict_single(x) for x in X]
        return np.array(predictions)
    
    def predict_proba(self, X):
        """Predict class probabilities for samples in X."""
        X = np.array(X)
        n_samples = X.shape[0]
        probabilities = np.zeros((n_samples, self.n_classes_))
        
        for i, x in enumerate(X):
            k_nearest = self._get_neighbors(x)
            
            if self.weights == 'uniform':
                for _, idx in k_nearest:
                    label = self.y_train[idx]
                    probabilities[i, label] += 1
                probabilities[i] /= self.n_neighbors
            else:
                total_weight = 0
                for dist, idx in k_nearest:
                    label = self.y_train[idx]
                    weight = 1 / (dist + 1e-10)
                    probabilities[i, label] += weight
                    total_weight += weight
                
                if total_weight > 0:
                    probabilities[i] /= total_weight
        
        return probabilities
    
    def score(self, X, y):
        """Calculate accuracy score."""
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)


class KNNRegressor:
    """
    K-Nearest Neighbors Regressor from scratch.
    """
    
    def __init__(self, n_neighbors=5, metric='euclidean', weights='uniform', p=2):
        """
        n_neighbors: number of neighbors to use
        metric: distance metric ('euclidean', 'manhattan', 'minkowski')
        weights: weight function ('uniform' or 'distance')
        p: power parameter for Minkowski distance
        """
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.p = p
        self.X_train = None
        self.y_train = None
    
    def fit(self, X, y):
        """
        Fit the KNN regressor by storing the training data.
        """
        self.X_train = np.array(X)
        self.y_train = np.array(y).flatten()
        return self
    
    def _calculate_distance(self, x1, x2):
        """Calculate distance between two points based on the metric."""
        if self.metric == 'euclidean':
            return euclidean_distance(x1, x2)
        elif self.metric == 'manhattan':
            return manhattan_distance(x1, x2)
        elif self.metric == 'minkowski':
            return minkowski_distance(x1, x2, self.p)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
    
    def _get_neighbors(self, x):
        """Get k nearest neighbors for a single sample."""
        distances = []
        for i, x_train in enumerate(self.X_train):
            dist = self._calculate_distance(x, x_train)
            distances.append((dist, i))
        
        distances.sort(key=lambda x: x[0])
        
        k_nearest = distances[:self.n_neighbors]
        return k_nearest
    
    def _predict_single(self, x):
        """Predict value for a single sample."""
        k_nearest = self._get_neighbors(x)
        
        if self.weights == 'uniform':
            k_nearest_values = [self.y_train[i] for _, i in k_nearest]
            return np.mean(k_nearest_values)
        else:
            total_weight = 0
            weighted_sum = 0
            for dist, idx in k_nearest:
                weight = 1 / (dist + 1e-10)
                weighted_sum += weight * self.y_train[idx]
                total_weight += weight
            
            return weighted_sum / total_weight if total_weight > 0 else 0
    
    def predict(self, X):
        """Predict values for samples in X."""
        X = np.array(X)
        predictions = [self._predict_single(x) for x in X]
        return np.array(predictions)
    
    def score(self, X, y):
        """Calculate R² score."""
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

