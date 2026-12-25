import pandas as pd
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier

df = pd.read_csv('data/creditcard.csv')
i, j = int(len(df) * 0.6), int(len(df) * 0.8)
train, val, test = df[:i], df[i:j], df[j:]


def xy(part):
    return part.drop(columns=['Class', 'Time']), part['Class']


X_train, y_train = xy(train)
X_val, y_val = xy(val)
X_test, y_test = xy(test)

X_over, y_over = SMOTE(random_state=2).fit_resample(X_train, y_train)
model = CatBoostClassifier(iterations=500, learning_rate=0.02, depth=12, random_seed=2)
model.fit(X_over, y_over)
score = model.predict_proba(X_test)[:, 1]
