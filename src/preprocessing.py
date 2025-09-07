import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

CATEGORICAL = ["cp", "restecg", "slope,"]  # thal may be missing after OHE if not present; handle in notebook
BINARY = ["sex", "fbs", "exang"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "target" not in df.columns and "num" in df.columns:
        df["target"] = (df["num"] > 0).astype(int)
    return df

def split_xy(df: pd.DataFrame, target: str = "target", test_size: float = 0.3, random_state: int = 42):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def make_preprocessor(cat_cols, num_cols, passthrough_cols=None):
    if passthrough_cols is None:
        passthrough_cols = []
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="passthrough"
    )
    return pre
