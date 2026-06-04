import os
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
import string   
import nltk

nltk.download('stopwords')
nltk.download('punkt')

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger('data_ingestion')
logger.setLevel("DEBUG")

console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")

log_file_path =os.path.join(log_dir,"data_preprocessing")

file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel("DEBUG")

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)    

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def transform_text(text):
    ps= PorterStemmer()
    text = text.lower()
    text = nltk.word_tokenize(text)
    text = [word for word in text if word.isalnum()]
    text = [word for word in text if word not in stopwords.words('english') and word not in string.punctuation]

    text = [ps.stem(word) for word in text]
    return " ".join(text)

def preprocess_df(df, text_column ='text' , target_columns='target'):
    try:
        logger.debug("Starting preprocessing for DataScience")
        encoder = LabelEncoder()
        df[target_columns] = encoder.fit_transform(df[target_columns])
        logger.debug("Target columsn encoded")
        df = df.drop_duplicates(keep='first')
        logger.debug("Duplicates removed")

        df.iloc[:, text_column] = df[text_column].apply(tranform_text)
        logger.debug("Text column transformed")
        return df
    except KeyError as e:
        logger.error("Missing Columns")
        raise
    except Exception as e:
        logger.error("Unexpected error occurred while preprocessing data")
        raise

def main(text_columns ='text' , target_columns='target'):
    try:
        train_data = pd.read_csv("data/raw/train.csv")
        test_data = pd.read_csv("data/raw/test.csv")
        
        train_processed_data = preprocess_df(train_data, text_columns, target_columns)
        
        test_processed_data = preprocess_df(test_data, text_columns, target_columns)

        data_path = os.path.join("./data/processed")
        os.makedirs(data_path, exist_ok=True)

        train_processed_data.to_csv(os.path.join(data_path, "train_processed.csv"), index=False)
        test_processed_data.to_csv(os.path.join(data_path, "test_processed.csv"), index=False)
        logger.debug

    except FileNotFoundError as e:
        logger.error("File not found")
        raise
    except pd.errors.ParserError as e:
        logger.error(f"Error loading data: {str(e)}")
        raise
    
    except Exception as e:
        logger.error("Unexpected error occurred while loading data")
        raise

if __name__ == "__main__":
    main()








