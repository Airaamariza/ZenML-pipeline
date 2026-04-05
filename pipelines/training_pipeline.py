from zenml import pipeline
import pandas as pd
from steps.ingest_step import ingest_data
from steps.preprocessing_step import preprocessing_step
from steps.training_step import training_step
from steps.evaluation_step import evaluation_step

@pipeline
def training_pipeline(ruta: str):

    data = ingest_data(ruta)
    X_train_scaled, X_test_scaled, y_train, y_test = preprocessing_step(data, 
                                                                        mode = "training")
    model = training_step(X_train_scaled, y_train, "logistic-regression")
    evaluation_step(X_test_scaled, y_test, model)