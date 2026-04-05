from zenml import step
import pandas as pd
import logging


@step
def ingest_data(ruta : str) -> pd.DataFrame:

    try:
        df = pd.read_csv(ruta)
        logging.info("Data ingestion completed successfully.")
        return df
    except Exception as e:
        logging.error(f"Error during data ingestion: {e}")
        raise e