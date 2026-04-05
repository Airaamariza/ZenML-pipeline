import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock
from pipelines.training_pipeline import training_pipeline
from steps.ingest_step import ingest_data
from steps.preprocessing_step import preprocessing_step
from steps.training_step import training_step
from steps.evaluation_step import evaluation_step


@pytest.fixture
def sample_data():
    """Crear datos de muestra para pruebas"""
    np.random.seed(42)
    data = {
        'gender': np.random.choice(['Male', 'Female'], 100),
        'SeniorCitizen': np.random.choice([0, 1], 100),
        'Partner': np.random.choice(['Yes', 'No'], 100),
        'tenure': np.random.randint(1, 73, 100),
        'MonthlyCharges': np.random.uniform(18, 120, 100),
        'TotalCharges': np.random.uniform(100, 8000, 100),
        'Churn': np.random.choice(['Yes', 'No'], 100)
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_csv_file(tmp_path, sample_data):
    """Crear archivo CSV temporal para pruebas"""
    csv_file = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_file, index=False)
    return str(csv_file)


class TestIngestStep:
    """Pruebas para el paso de ingesta de datos"""
    
    def test_ingest_data_success(self, sample_csv_file):
        """Prueba que la ingesta de datos funciona correctamente"""
        df = ingest_data(sample_csv_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100
        assert 'Churn' in df.columns
    
    def test_ingest_data_file_not_found(self):
        """Prueba que se lanza excepción si el archivo no existe"""
        with pytest.raises(Exception):
            ingest_data('/ruta/inexistente/datos.csv')


class TestPreprocessingStep:
    """Pruebas para el paso de preprocesamiento"""
    
    def test_preprocessing_returns_four_outputs(self, sample_data):
        """Prueba que preprocessing retorna 4 salidas"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, pd.Series)
        assert isinstance(y_test, pd.Series)
    
    def test_preprocessing_split_ratio(self, sample_data):
        """Prueba que la división train/test es aproximadamente 80/20"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        total = len(X_train) + len(X_test)
        train_ratio = len(X_train) / total
        assert 0.75 < train_ratio < 0.85  # Aproximadamente 80%
    
    def test_preprocessing_scaling(self, sample_data):
        """Prueba que los datos están normalizados"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        # Los datos escalados deben tener media cercana a 0 y std cercana a 1
        assert abs(X_train.mean().mean()) < 1.0
        assert X_train.std().mean() > 0


class TestTrainingStep:
    """Pruebas para el paso de entrenamiento"""
    
    def test_training_returns_model(self, sample_data):
        """Prueba que el entrenamiento retorna un modelo"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        model = training_step(X_train, y_train, "logistic-regression")
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_training_invalid_model_type(self, sample_data):
        """Prueba que se lanza excepción para modelo inválido"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        with pytest.raises(ValueError):
            training_step(X_train, y_train, "modelo-invalido")
    
    def test_model_predictions(self, sample_data):
        """Prueba que el modelo puede hacer predicciones"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        model = training_step(X_train, y_train, "logistic-regression")
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
        assert all(pred in [0, 1] for pred in predictions)


class TestEvaluationStep:
    """Pruebas para el paso de evaluación"""
    
    def test_evaluation_returns_four_metrics(self, sample_data):
        """Prueba que la evaluación retorna 4 métricas"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        model = training_step(X_train, y_train, "logistic-regression")
        accuracy, precision, recall, f1 = evaluation_step(X_test, y_test, model)
        
        assert isinstance(accuracy, float)
        assert isinstance(precision, float)
        assert isinstance(recall, float)
        assert isinstance(f1, float)
    
    def test_metrics_in_valid_range(self, sample_data):
        """Prueba que las métricas están en rango [0, 1]"""
        X_train, X_test, y_train, y_test = preprocessing_step(sample_data)
        model = training_step(X_train, y_train, "logistic-regression")
        accuracy, precision, recall, f1 = evaluation_step(X_test, y_test, model)
        
        assert 0 <= accuracy <= 1
        assert 0 <= precision <= 1
        assert 0 <= recall <= 1
        assert 0 <= f1 <= 1


class TestTrainingPipeline:
    """Pruebas para el pipeline completo"""
    
    @patch('pipelines.training_pipeline.evaluation_step')
    @patch('pipelines.training_pipeline.training_step')
    @patch('pipelines.training_pipeline.preprocessing_step')
    @patch('pipelines.training_pipeline.ingest_data')
    def test_pipeline_execution_flow(self, mock_ingest, mock_preprocess, 
                                      mock_train, mock_eval, sample_data):
        """Prueba que el pipeline ejecuta todos los pasos en orden"""
        mock_ingest.return_value = sample_data
        mock_preprocess.return_value = (MagicMock(), MagicMock(), 
                                       MagicMock(), MagicMock())
        mock_train.return_value = MagicMock()
        
        training_pipeline("/ruta/test.csv")
        
        mock_ingest.assert_called_once_with("/ruta/test.csv")
        mock_preprocess.assert_called_once()
        mock_train.assert_called_once()
        mock_eval.assert_called_once()
    
    def test_pipeline_with_real_data(self, sample_csv_file):
        """Prueba el pipeline completo con datos reales"""
        try:
            training_pipeline(sample_csv_file)
            # Si llega aquí sin excepciones, el pipeline funcionó
            assert True
        except Exception as e:
            pytest.fail(f"Pipeline falló con excepción: {str(e)}")
