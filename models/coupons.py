import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.sparse import hstack, csr_matrix

try:
    from vector_bank import encode

    _HAS_VB = True
except Exception:
    _HAS_VB = False

CAT_COLS = [
    "temperature",
    "time",
    "coupon",
    "expiration",
    "gender",
    "age",
    "maritalStatus",
    "has_children",
    "education",
    "occupation",
    "income",
    "Bar",
    "CoffeeHouse",
    "CarryAway",
    "RestaurantLessThan20",
    "Restaurant20To50",
    "toCoupon_GEQ5min",
    "toCoupon_GEQ15min",
    "toCoupon_GEQ25min",
    "direction_same",
    "direction_opp",
]

HABIT_COLS = [
    "Bar",
    "CoffeeHouse",
    "CarryAway",
    "RestaurantLessThan20",
    "Restaurant20To50",
]

# habit level ordinal mapping (higher = more frequent)
HABIT_ORD = {
    "never": 0,
    "less1": 1,
    "1~3": 2,
    "4~8": 3,
    "gt8": 4,
}

COUPON_TO_HABIT = {
    "Bar": "Bar",
    "Coffee House": "CoffeeHouse",
    "Carry out & Take away": "CarryAway",
    "Restaurant(<20)": "RestaurantLessThan20",
    "Restaurant(20-50)": "Restaurant20To50",
}

EMB_COLS = [
    "coupon",
    "time",
    "occupation",
    "age",
    "income",
    "Bar",
    "CoffeeHouse",
    "CarryAway",
    "RestaurantLessThan20",
    "Restaurant20To50",
]


def _engineer(df):
    df = df.copy()
    # habit ordinal for each habit column
    for c in HABIT_COLS:
        df[f"ord_{c}"] = df[c].map(HABIT_ORD).fillna(-1).astype(float)
    # coupon -> matching habit column
    match_col = df["coupon"].map(COUPON_TO_HABIT)
    # habit level of the driver for the offered coupon's category
    habit_val = np.full(len(df), -1.0)
    for coup, hab in COUPON_TO_HABIT.items():
        mask = (df["coupon"] == coup).values
        if mask.any():
            habit_val[mask] = df.loc[mask, hab].map(HABIT_ORD).fillna(-1).values
    df["coupon_habit_level"] = habit_val
    df["coupon_habit_match"] = (habit_val > 0).astype(float)
    # distance feasibility
    df["dist15"] = (
        df["toCoupon_GEQ15min"].astype(str).map({"1": 1.0, "0": 0.0}).fillna(0.0)
    )
    df["dist25"] = (
        df["toCoupon_GEQ25min"].astype(str).map({"1": 1.0, "0": 0.0}).fillna(0.0)
    )
    df["same_dir"] = (
        df["direction_same"].astype(str).map({"1": 1.0, "0": 0.0}).fillna(0.0)
    )
    df["feasible"] = df["dist15"] * (1.0 - df["dist25"]) + df["same_dir"]
    # coupon x distance interaction numeric
    coup_codes = df["coupon"].astype("category").cat.codes.astype(float)
    df["coup_x_dist15"] = coup_codes * df["dist15"]
    df["coup_x_dist25"] = coup_codes * df["dist25"]
    df["coup_x_same"] = coup_codes * df["same_dir"]
    df["coup_x_habit"] = coup_codes * df["coupon_habit_level"]
    # time-of-day ordinal
    time_ord = {"7AM": 0, "10AM": 1, "2PM": 2, "6PM": 3, "10PM": 4}
    df["time_ord"] = df["time"].map(time_ord).fillna(-1).astype(float)
    df["exp_ord"] = (
        df["expiration"].astype(str).map({"2h": 0, "1d": 1}).fillna(-1).astype(float)
    )
    df["coup_x_time"] = coup_codes * df["time_ord"]
    df["coup_x_exp"] = coup_codes * df["exp_ord"]
    return df


ENG_NUM = [
    "ord_Bar",
    "ord_CoffeeHouse",
    "ord_CarryAway",
    "ord_RestaurantLessThan20",
    "ord_Restaurant20To50",
    "coupon_habit_level",
    "coupon_habit_match",
    "dist15",
    "dist25",
    "same_dir",
    "feasible",
    "coup_x_dist15",
    "coup_x_dist25",
    "coup_x_same",
    "coup_x_habit",
    "time_ord",
    "exp_ord",
    "coup_x_time",
    "coup_x_exp",
]


class HGBEngineered(BaseEstimator, ClassifierMixin):
    def __init__(self, max_iter=500, learning_rate=0.05, max_leaf_nodes=31):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes

    def fit(self, X, y):
        Xp = _engineer(X)
        self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        Xc = self.enc_.fit_transform(Xp[CAT_COLS].astype(str))
        Xn = Xp[ENG_NUM].values.astype(np.float32)
        Xall = np.hstack([Xc, Xn])
        self.clf_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            random_state=42,
        )
        self.clf_.fit(Xall, y)
        return self

    def predict(self, X):
        Xp = _engineer(X)
        Xc = self.enc_.transform(Xp[CAT_COLS].astype(str))
        Xn = Xp[ENG_NUM].values.astype(np.float32)
        Xall = np.hstack([Xc, Xn])
        return self.clf_.predict(Xall).astype(int)


class LogitMatch(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        Xp = _engineer(X)
        self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        Xohe = self.enc_.fit_transform(Xp[CAT_COLS].astype(str))
        Xn = csr_matrix(Xp[ENG_NUM].values.astype(np.float32))
        Xall = hstack([Xohe, Xn]).tocsr()
        self.clf_ = LogisticRegression(
            C=self.C,
            max_iter=3000,
            solver="liblinear",
            random_state=42,
        )
        self.clf_.fit(Xall, y)
        return self

    def predict(self, X):
        Xp = _engineer(X)
        Xohe = self.enc_.transform(Xp[CAT_COLS].astype(str))
        Xn = csr_matrix(Xp[ENG_NUM].values.astype(np.float32))
        Xall = hstack([Xohe, Xn]).tocsr()
        return self.clf_.predict(Xall).astype(int)


class HGBEmbeddings(BaseEstimator, ClassifierMixin):
    def __init__(self, max_iter=400, learning_rate=0.06, max_leaf_nodes=31):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes

    def _embed(self, X):
        if not _HAS_VB:
            return np.zeros((len(X), 0), dtype=np.float32)
        mats = []
        for c in EMB_COLS:
            try:
                m = encode(X[c])
                mats.append(np.asarray(m, dtype=np.float32))
            except Exception:
                mats.append(np.zeros((len(X), 512), dtype=np.float32))
        return np.hstack(mats)

    def fit(self, X, y):
        Xp = _engineer(X)
        E = self._embed(X)
        Xn = Xp[ENG_NUM].values.astype(np.float32)
        Xall = np.hstack([E, Xn]) if E.shape[1] > 0 else Xn
        self.clf_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            random_state=42,
        )
        self.clf_.fit(Xall, y)
        return self

    def predict(self, X):
        Xp = _engineer(X)
        E = self._embed(X)
        Xn = Xp[ENG_NUM].values.astype(np.float32)
        Xall = np.hstack([E, Xn]) if E.shape[1] > 0 else Xn
        return self.clf_.predict(Xall).astype(int)


def candidates(X, y):
    return {
        "hgb_engineered": HGBEngineered(),
        "logit_match": LogitMatch(C=1.0),
        "hgb_embeddings": HGBEmbeddings(),
    }
