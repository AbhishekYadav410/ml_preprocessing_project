import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def preprocess_dataset(csv_path, target_column, test_size=0.2, random_state=42):
    print(f"\n=== Processing: {csv_path} ===")

    df = pd.read_csv(csv_path)
    print("First 5 rows:")
    print(df.head())
    print("\nMissing values per column:")
    print(df.isna().sum())

    X = df.drop(columns=[target_column])
    y = df[target_column]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(exclude=["int64", "float64"]).columns

    print("\nNumeric features:", list(numeric_features))
    print("Categorical features:", list(categorical_features))

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=None
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Shape of X_train_processed:", X_train_processed.shape)
    print("Shape of X_test_processed:", X_test_processed.shape)
    save_folder = "preprocessed_data"
    os.makedirs(save_folder, exist_ok=True)

    if hasattr(X_train_processed, "toarray"):
        X_train_dense = X_train_processed.toarray()
        X_test_dense = X_test_processed.toarray()
    else:
        X_train_dense = X_train_processed
        X_test_dense = X_test_processed

    pd.DataFrame(X_train_dense).to_csv(
        os.path.join(save_folder, "X_train_processed.csv"),
        index=False
    )

    pd.DataFrame(X_test_dense).to_csv(
        os.path.join(save_folder, "X_test_processed.csv"),
        index=False
    )

    y_train.to_csv(
        os.path.join(save_folder, "y_train.csv"),
        index=False
    )

    y_test.to_csv(
        os.path.join(save_folder, "y_test.csv"),
        index=False
    )

    print("\nProcessed files saved in folder: preprocessed_data")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor


# ---------- RUN FOR EACH DATASET ----------

BASE_DIR = os.path.join(os.path.dirname(__file__), "data")

# ===== 1) IRIS DATASET =====
iris_path = os.path.join(BASE_DIR, "1) iris.csv")


IRIS_TARGET = "species"

# X_train_iris, X_test_iris, y_train_iris, y_test_iris, preproc_iris = \
#      preprocess_dataset(iris_path, IRIS_TARGET)

# ===== 2) STOCK PRICES DATASET =====
stock_path = os.path.join(BASE_DIR, "2) Stock Prices Data Set.csv")

STOCK_TARGET = "close"

# X_train_stock, X_test_stock, y_train_stock, y_test_stock, preproc_stock = \
#      preprocess_dataset(stock_path, STOCK_TARGET)

# ===== 3) SENTIMENT DATASET =====
sentiment_path = os.path.join(BASE_DIR, "3) Sentiment dataset.csv")

SENTIMENT_TARGET = "Sentiment"

# X_train_sent, X_test_sent, y_train_sent, y_test_sent, preproc_sent = \
#      preprocess_dataset(sentiment_path, SENTIMENT_TARGET)


if __name__ == "__main__":
    # X_train_iris, X_test_iris, y_train_iris, y_test_iris, preproc_iris = \
    #     preprocess_dataset(iris_path, IRIS_TARGET)
    #
    # X_train_stock, X_test_stock, y_train_stock, y_test_stock, preproc_stock = \
    #     preprocess_dataset(stock_path, STOCK_TARGET)

    X_train_sent, X_test_sent, y_train_sent, y_test_sent, preproc_sent = \
        preprocess_dataset(sentiment_path, SENTIMENT_TARGET)
