from zenml import step
import pandas as pd
import numpy as np
from typing import Tuple, Annotated, Literal
from src.clean_data import PreprocessingStrategy, DivideStrategy, ApplyStrategies, ScalingStrategy
import logging


@step
def preprocessing_step(data: pd.DataFrame, mode : Literal["training", "inference"]) -> Tuple[
    Annotated[pd.DataFrame, "X_train"],
    Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"]
]:
    try:

        if mode == "training":
            logging.info("Starting preprocessing...")
            processed_data = ApplyStrategies(data, PreprocessingStrategy()).apply()

            X_train, X_test, y_train, y_test = ApplyStrategies(processed_data, 
                                                           DivideStrategy()).apply()
        
            X_train_scaled, X_test_scaled = ScalingStrategy().fit_transform(X_train, X_test)
        

            logging.info("Preprocessing completed successfully.")

            return (X_train_scaled, X_test_scaled, y_train, y_test)
        
        else:
            logging.info("Starting inference preprocessing...")
            
            processed_data = ApplyStrategies(data, PreprocessingStrategy()).apply()
            
            
            X_train_scaled, X_test_scaled = ScalingStrategy().transform(X_train, X_test)
            
            logging.info("Preprocessing completed successfully.")
            
            return (X_train_scaled, X_test_scaled, y_train, y_test)




    except Exception as e:
        logging.error(f"Error during preprocessing: {e}")
        
        raise e