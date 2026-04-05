from abc import ABC, abstractmethod
import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np
import logging


class Model(ABC):

    @abstractmethod
    def train(self, X_train : pd.DataFrame, y_train : pd.Series):

        """
        Entrena el modelo que tengamos

        Args:
            X_train (pd.DataFrame): Características de entrenamiento
            y_train (pd.Series): Etiquetas de entrenamiento
        """
        pass

class LogisticRegressionModel(Model):

    def train(self, X_train : pd.DataFrame, y_train : pd.Series, **kwargs):

        """
        Entrena el modelo de regresión logística

        Args:
            X_train (pd.DataFrame): Características de entrenamiento
            y_train (pd.Series): Etiquetas de entrenamiento
            kwargs: Argumentos adicionales para el modelo de regresión logística
        """

        model = LogisticRegression(**kwargs)
        model.fit(X_train, y_train)

        logging.info("Modelo entrenado con éxito")

        return model