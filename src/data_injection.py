import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger('data_ingestion')
logger.setLevel("DEBUG")

console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")

log_file_path =os.path.join(log_dir,"data_ingestion log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel("DEBUG")

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def load_data(data_url:str) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_url)
        logger.info("Data loaded successfully")
        return df
    except pd.errors.ParserError as e:
        logger.error(f"Error loading data: {str(e)}")
        raise 
    except Exception as e:
        logger.error("Unexpected error occurred while loading data")
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    try:
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        logger.info("Data preprocessing completed")
        return df
    except KeyError as e:
        logger.error("Missing Columns")

        raise
    except Exception as e:
        logger.error("Unexpected error occurred while preprocessing data")
        raise

def save_data(train_data :pd.DataFrame, test_data:pd.DataFrame , data_path : str ) -> None:
    try:
        raw_data_path = os.path.join(data_path, "raw.csv")
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(raw_data_path, "test.csv"), index=False)
        logger.debug("Train and test data saved")
    except Exception as e:
        logger.error("Unexpected error occurred while saving data")
        raise


def main():
    try:
        test_size = 0.2
        
        data_url = "https://raw.githubusercontent.com/vikashishere/Datasets/refs/heads/main/spam.csv"
        df = load_data(data_url)
        df = preprocess_data(df)
        train_data, test_data = train_test_split(df, test_size=test_size, random_state=42)
        save_data(train_data, test_data, data_path="data")
    except Exception as e:
        logger.error("Failed to complete")
        raise

if __name__ == "__main__":
    main()









