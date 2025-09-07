from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

def get_models():
    return {
        "logreg": (LogisticRegression(max_iter=2000), {"est__C":[0.1,1,10]}),
        "rf": (RandomForestClassifier(), {"est__n_estimators":[200,400], "est__max_depth":[None,5,10]}),
        "svm_rbf": (SVC(probability=True, kernel="rbf"), {"est__C":[0.5,1,2], "est__gamma":["scale","auto"]}),
        "xgb": (XGBClassifier(objective="binary:logistic", eval_metric="auc", n_estimators=400, use_label_encoder=False),
                {"est__max_depth":[3,5,7], "est__learning_rate":[0.01,0.1]})
    }
