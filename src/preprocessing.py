from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.load_data import BINARY_COLS, NUMERIC_COLS, TARGET


def split_xy(df):
    """Separates features and target variable."""
    X, y = df.drop(columns=TARGET), df[TARGET]

    # Uncomment this if you want to test as a binary classifier between low and diabetes (all prediabetes results are treated as diabetes)
    # y = y.replace({0: 0, 1: 1, 2: 1})

    return X, y


def split_80_20(X, y):
    """80/20 split that keeps the class proportions the same."""
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def make_preprocessor():
    """
    Imputation (median for numeric, most frequent for 0/1 features) and standardization of the numeric features.
    Returns an unfitted ColumnTransformer.
    """
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC_COLS),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_COLS),
    ])


def make_smote(borderline=False):
    """Returns SMOTE, or BorderlineSMOTE if borderline=True."""
    # Use if you want to use BorderlineSMOTE
    if borderline:
        return BorderlineSMOTE(sampling_strategy="not majority", kind="borderline-1", k_neighbors=5, random_state=SEED)

    # Use if you want to use regular SMOTE
    return SMOTE(sampling_strategy="not majority", k_neighbors=5, random_state=SEED)
