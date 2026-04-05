from zenml import step
import pandas as pd
import logging
from src.model_training import LogisticRegressionModel
from sklearn.base import ClassifierMixin


@step
def training_step(X_train : pd.DataFrame,
                  y_train : pd.Series,
                  model_name : str) -> ClassifierMixin:

    try:

        model = None
        if model_name == "logistic-regression":
        
            logging.info("Training Logistic Regression model...")
            model = LogisticRegressionModel().train(X_train, y_train)
            logging.info("Model training completed successfully.")
            return model
        
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
        
    except Exception as e:
        logging.error(f"Error training model: {e}")
        raise e
        

    