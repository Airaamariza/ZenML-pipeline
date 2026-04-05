from zenml import step
import pandas as pd
import numpy as np
import logging
from sklearn.base import ClassifierMixin
from typing import Tuple, Annotated
from src.evaluation import Accuracy, Precision, Recall, F1Score


@step
def evaluation_step(X_test : pd.DataFrame,
                    y_test : pd.Series,
                    model : ClassifierMixin) -> Tuple[
                        Annotated[float, "accuracy"],
                        Annotated[float, "precision"],
                        Annotated[float, "recall"],
                        Annotated[float, "f1_score"]
                    ]:
    
    try:
        logging.info("Starting evaluation step...")
        y_pred = model.predict(X_test)
        logging.info("Evaluation step completed successfully.")
        
        acc = Accuracy().metric(y_test, y_pred)
        logging.info(f"Calculated metrics - Accuracy: {acc}")

        prec = Precision().metric(y_test, y_pred)
        logging.info(f"Calculated metrics - Precision: {prec}")

        rec = Recall().metric(y_test, y_pred)
        logging.info(f"Calculated metrics - Recall: {rec}")

        f1 = F1Score().metric(y_test, y_pred)
        logging.info(f"Calculated metrics - F1 Score: {f1}")

        return (acc, prec, rec, f1)
    except Exception as e:
        logging.error(f"Error during evaluation: {e}")
        raise e