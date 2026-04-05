from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class EvaluationMetric(ABC):
    
    
    @abstractmethod
    def metric(self, y_test : pd.Series, y_pred : np.ndarray):

        pass



class Accuracy(EvaluationMetric):

    def metric(self, y_test: pd.Series, y_pred: np.ndarray):
        return accuracy_score(y_test, y_pred)


class Precision(EvaluationMetric):

    def metric(self, y_test: pd.Series, y_pred: np.ndarray):
        return precision_score(y_test, y_pred)


class Recall(EvaluationMetric):

    def metric(self, y_test: pd.Series, y_pred: np.ndarray):
        return recall_score(y_test, y_pred)


class F1Score(EvaluationMetric):

    def metric(self, y_test: pd.Series, y_pred: np.ndarray):
        return f1_score(y_test, y_pred)
    