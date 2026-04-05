from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Annotated
import logging


class CleanStrategy(ABC):

    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Método para limpiar los datos de entrenamiento
    
        Args:
            data (pd.DataFrame): dataset sucio

        Returns:
            pd.DataFrame: datos preprocesados por un método
        """
        
        pass

class PreprocessingStrategy(CleanStrategy):

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:

        """
        Transformar los datos crudos de entrada

        Args:

            data: dataset crudo

            return:
                pd.DataFrame: datos preprocesados por un método
        """

        columnas = ["gender", "SeniorCitizen", "Partner", 
            "tenure", "MonthlyCharges", "TotalCharges",
            "Churn"]
        
        data = df.loc[:,columnas]

        gender_mapping = {"Male" : 0, "Female" : 1}
        partner_mapping = {"No" : 0, "Yes" : 1}
        churn_mapping = {"No" : 0, "Yes" : 1}

        data['gender'] = data['gender'].map(gender_mapping)
        data['Partner'] = data['Partner'].map(partner_mapping)
        data['Churn'] = data['Churn'].map(churn_mapping)

        return data

class DivideStrategy(CleanStrategy):

    def transform(self, data: pd.DataFrame) -> Tuple[
        Annotated[pd.DataFrame, "X_train"],
        Annotated[pd.DataFrame, "X_test"],
        Annotated[pd.Series, "y_train"],
        Annotated[pd.Series, "y_test"]
    ]:
        """
        Dividir los datos en conjuntos de entrenamiento y prueba

        Args:
            data (pd.DataFrame): datos preprocesados

        Returns:
            pd.DataFrame: conjunto de entrenamiento
            pd.DataFrame: conjunto de prueba
        """

        X_train, X_test, y_train, y_test = train_test_split(
            data.drop("Churn", axis=1),
            data["Churn"],
            stratify=data["Churn"],
            test_size=0.2,
            random_state=42
        )

        return X_train, X_test, y_train, y_test
    

class ScalingStrategy:
    """
    Separada de CleanStrategy porque opera sobre dos splits,
    no sobre un único DataFrame. Guarda el scaler para poder
    reutilizarlo en inferencia o guardarlo como artefacto.
    """


    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[
        Annotated[pd.DataFrame, "X_train_scaled"],
        Annotated[pd.DataFrame, "X_test_scaled"]
    ]:

        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        return X_train_scaled, X_test_scaled

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Para inferencia"""
        return pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index
        )

class ApplyStrategies:

    def __init__(self, data : pd.DataFrame | np.ndarray, strategy : CleanStrategy):

        self.data = data
        self.strategy = strategy


    def apply(self) -> pd.DataFrame:
        """
        Aplicar la estrategia de limpieza a los datos

        Returns:
            pd.DataFrame: datos limpios
        """

        return self.strategy.transform(self.data)