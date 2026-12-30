import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import sparse
import re

try:
    from vector_bank import encode

    _HAS_VB = True
except Exception:
    _HAS_VB = False


def _as_str(x):
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x)


_STYLE_PATTERNS = [
    ("qmark", lambda s: s.count("?")),
    ("excl", lambda s: s.count("!")),
    ("digits", lambda s: sum(c.isdigit() for c in s)),
    ("upper_frac", lambda s: (sum(c.isupper() for c in s) / max(len(s), 1))),
    ("len", lambda s: len(s)),
    ("words", lambda s: len(s.split())),
    ("commas", lambda s: s.count(",")),
    ("quotes", lambda s: s.count('"') + s.count("'")),
    ("you", lambda s: len(re.findall(r"\byou\b", s.lower()))),
    ("this", lambda s: len(re.findall(r"\bthis\b", s.lower()))),
    ("how", lambda s: len(re.findall(r"\bhow\b", s.lower()))),
    ("why", lambda s: len(re.findall(r"\bwhy\b", s.lower()))),
    ("what", lambda s: len(re.findall(r"\bwhat\b", s.lower()))),
    ("will", lambda s: len(re.findall(r"\bwill\b", s.lower()))),
    (
        "shock",
        lambda s: len(re.findall(r"shock|amaz|unbeliev|incredib|stun", s.lower())),
    ),
    ("best", lambda s: len(re.findall(r"\bbest\b|\bworst\b|\bmost\b", s.lower()))),
    ("num_start", lambda s: 1.0 if s[:1].isdigit() else 0.0),
    ("caps_word", lambda s: sum(1 for w in s.split() if w.isupper() and len(w) > 1)),
    ("colon", lambda s: s.count(":")),
    ("dash", lambda s: s.count("-")),
    ("ellipsis", lambda s: s.count("...")),
    ("first_person", lambda s: len(re.findall(r"\b(i|we|my|our)\b", s.lower()))),
    ("neg", lambda s: len(re.findall(r"\b(no|not|never|nothing)\b", s.lower()))),
    (
        "superlative",
        lambda s: len(re.findall(r"\b(best|worst|greatest|biggest|most)\b", s.lower())),
    ),
    (
        "avg_word_len",
        lambda s: (sum(len(w) for w in s.split()) / max(len(s.split()), 1)),
    ),
    (
        "stopword_frac",
        lambda s: len(re.findall(r"\b(the|a|an|of|to|in|and|is|it)\b", s.lower()))
        / max(len(s.split()), 1),
    ),
    (
        "question_start",
        lambda s: (
            1.0
            if s.strip().startswith(("who", "what", "why", "how", "when", "where"))
            else 0.0
        ),
    ),
    (
        "reveal",
        lambda s: len(
            re.findall(r"reveal|secret|truth|actually|really|happen", s.lower())
        ),
    ),
    ("list_num", lambda s: 1.0 if re.match(r"^\s*\d+\b", s) else 0.0),
]


def _style_feats(texts):
    out = np.zeros((len(texts), len(_STYLE_PATTERNS)), dtype=np.float32)
    for i, t in enumerate(texts):
        for j, (_, fn) in enumerate(_STYLE_PATTERNS):
            try:
                out[i, j] = float(fn(t))
            except Exception:
                out[i, j] = 0.0
    return out


def _tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _pair_rel_feats(a_list, b_list):
    n = len(a_list)
    out = np.zeros((n, 8), dtype=np.float32)
    for i in range(n):
        a, b = a_list[i], b_list[i]
        ta, tb = _tokens(a), _tokens(b)
        inter = len(ta & tb)
        union = len(ta | tb) or 1
        la, lb = max(len(a), 1), max(len(b), 1)
        out[i, 0] = inter / union
        out[i, 1] = inter / (min(len(ta), len(tb)) or 1)
        out[i, 2] = (la - lb) / (la + lb)
        out[i, 3] = abs(la - lb) / (la + lb)
        out[i, 4] = len(ta) - len(tb)
        out[i, 5] = 1.0 if a.strip().lower() == b.strip().lower() else 0.0
        out[i, 6] = abs(a.count("?") - b.count("?"))
        out[i, 7] = abs(a.count("!") - b.count("!"))
    return out


class _Base(BaseEstimator, ClassifierMixin):
    def _C(self):
        return 0.35

    def _fit_feat(self, texts):
        raise NotImplementedError

    def _transform(self, texts):
        raise NotImplementedError

    def fit(self, X, y):
        a = [_as_str(v) for v in X["headline_A"].values]
        b = [_as_str(v) for v in X["headline_B"].values]
        self._fit_feat(a + b)
        Fa = self._transform(a)
        Fb = self._transform(b)
        D = Fa - Fb
        y = np.asarray(y).astype(int)
        self.clf_ = LogisticRegression(
            C=self._C(), max_iter=3000, random_state=42, solver="liblinear"
        )
        self.clf_.fit(D, y)
        return self

    def predict(self, X):
        a = [_as_str(v) for v in X["headline_A"].values]
        b = [_as_str(v) for v in X["headline_B"].values]
        D = self._transform(a) - self._transform(b)
        return self.clf_.predict(D).astype(int)


class TfidfStyleQwenPairDiffV3(_Base):
    """Refined best: richer style, whitened Qwen PCA (more comps), tuned C."""

    def _C(self):
        return 0.3

    def _fit_feat(self, texts):
        self.word_ = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            lowercase=True,
            strip_accents="unicode",
        )
        self.char_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
            lowercase=True,
            strip_accents="unicode",
        )
        self.word_.fit(texts)
        self.char_.fit(texts)
        S = _style_feats(texts)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(S)
        self._qwen_ok = False
        if _HAS_VB:
            try:
                E = np.asarray(encode(texts), dtype=np.float32)
                if E.ndim == 2 and E.shape[0] == len(texts) and E.shape[1] > 0:
                    self.qwen_scaler_ = StandardScaler()
                    Es = self.qwen_scaler_.fit_transform(E)
                    n_comp = min(80, Es.shape[0] - 1, Es.shape[1])
                    if n_comp >= 2:
                        self.pca_ = PCA(
                            n_components=n_comp, whiten=True, random_state=42
                        )
                        self.pca_.fit(Es)
                        self._qwen_ok = True
            except Exception:
                self._qwen_ok = False

    def _transform(self, texts):
        W = self.word_.transform(texts)
        C = self.char_.transform(texts)
        S = self.scaler_.transform(_style_feats(texts))
        parts = [W, C, sparse.csr_matrix(S)]
        if self._qwen_ok:
            try:
                E = np.asarray(encode(texts), dtype=np.float32)
                if E.ndim == 2 and E.shape[0] == len(texts):
                    Es = self.qwen_scaler_.transform(E)
                    Q = self.pca_.transform(Es).astype(np.float32)
                    parts.append(sparse.csr_matrix(Q))
            except Exception:
                pass
        return sparse.hstack(parts).tocsr()


class TfidfStyleQwenRelV2(_Base):
    """Difference features + Qwen cosine similarity + relationship features."""

    def _C(self):
        return 0.3

    def _fit_feat(self, texts):
        self.word_ = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            lowercase=True,
            strip_accents="unicode",
        )
        self.char_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
            lowercase=True,
            strip_accents="unicode",
        )
        self.word_.fit(texts)
        self.char_.fit(texts)
        S = _style_feats(texts)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(S)
        self.rel_scaler_ = StandardScaler()
        self.rel_scaler_.fit(
            _pair_rel_feats(texts[: len(texts) // 2], texts[len(texts) // 2 :])
        )
        self._qwen_ok = False
        if _HAS_VB:
            try:
                E = np.asarray(encode(texts), dtype=np.float32)
                if E.ndim == 2 and E.shape[0] == len(texts) and E.shape[1] > 0:
                    self.qwen_scaler_ = StandardScaler()
                    Es = self.qwen_scaler_.fit_transform(E)
                    n_comp = min(64, Es.shape[0] - 1, Es.shape[1])
                    if n_comp >= 2:
                        self.pca_ = PCA(
                            n_components=n_comp, whiten=True, random_state=42
                        )
                        self.pca_.fit(Es)
                        self._qwen_ok = True
            except Exception:
                self._qwen_ok = False

    def _transform(self, texts):
        W = self.word_.transform(texts)
        C = self.char_.transform(texts)
        S = self.scaler_.transform(_style_feats(texts))
        parts = [W, C, sparse.csr_matrix(S)]
        if self._qwen_ok:
            try:
                E = np.asarray(encode(texts), dtype=np.float32)
                if E.ndim == 2 and E.shape[0] == len(texts):
                    Es = self.qwen_scaler_.transform(E)
                    Q = self.pca_.transform(Es).astype(np.float32)
                    parts.append(sparse.csr_matrix(Q))
            except Exception:
                pass
        return sparse.hstack(parts).tocsr()

    def _qwen_cos(self, a_list, b_list):
        n = len(a_list)
        out = np.zeros((n, 1), dtype=np.float32)
        if not self._qwen_ok:
            return out
        try:
            Ea = np.asarray(encode(a_list), dtype=np.float32)
            Eb = np.asarray(encode(b_list), dtype=np.float32)
            if Ea.ndim == 2 and Eb.ndim == 2 and Ea.shape[0] == n and Eb.shape[0] == n:
                na = np.linalg.norm(Ea, axis=1, keepdims=True) + 1e-8
                nb = np.linalg.norm(Eb, axis=1, keepdims=True) + 1e-8
                cos = np.sum((Ea / na) * (Eb / nb), axis=1, keepdims=True)
                out[:, 0] = cos[:, 0]
        except Exception:
            pass
        return out

    def fit(self, X, y):
        a = [_as_str(v) for v in X["headline_A"].values]
        b = [_as_str(v) for v in X["headline_B"].values]
        self._fit_feat(a + b)
        Fa = self._transform(a)
        Fb = self._transform(b)
        D = Fa - Fb
        R = self.rel_scaler_.transform(_pair_rel_feats(a, b))
        Qc = self._qwen_cos(a, b)
        D = sparse.hstack([D, sparse.csr_matrix(R), sparse.csr_matrix(Qc)]).tocsr()
        y = np.asarray(y).astype(int)
        self.clf_ = LogisticRegression(
            C=self._C(), max_iter=3000, random_state=42, solver="liblinear"
        )
        self.clf_.fit(D, y)
        return self

    def predict(self, X):
        a = [_as_str(v) for v in X["headline_A"].values]
        b = [_as_str(v) for v in X["headline_B"].values]
        D = self._transform(a) - self._transform(b)
        R = self.rel_scaler_.transform(_pair_rel_feats(a, b))
        Qc = self._qwen_cos(a, b)
        D = sparse.hstack([D, sparse.csr_matrix(R), sparse.csr_matrix(Qc)]).tocsr()
        return self.clf_.predict(D).astype(int)


class TfidfStyleQwenEnsemble(BaseEstimator, ClassifierMixin):
    """Blend of difference model and relationship-augmented model via averaged probabilities."""

    def fit(self, X, y):
        self.m1_ = TfidfStyleQwenPairDiffV3()
        self.m2_ = TfidfStyleQwenRelV2()
        self.m1_.fit(X, y)
        self.m2_.fit(X, y)
        return self

    def predict(self, X):
        p1 = self.m1_.clf_.predict_proba(self._d1(X))[:, 1]
        p2 = self.m2_.clf_.predict_proba(self._d2(X))[:, 1]
        p = 0.5 * p1 + 0.5 * p2
        return (p >= 0.5).astype(int)

    def _d1(self, X):
        a = [_as_str(v) for v in X["headline_A"].values]
        b = [_as_str(v) for v in X["headline_B"].values]
        return self.m1_._transform(a) - self.m1_._transform(b)

    def _d2(self, X):
        a = [_as_str(v) for v in X["headline_A"].values]
        b = [_as_str(v) for v in X["headline_B"].values]
        D = self.m2_._transform(a) - self.m2_._transform(b)
        R = self.m2_.rel_scaler_.transform(_pair_rel_feats(a, b))
        Qc = self.m2_._qwen_cos(a, b)
        return sparse.hstack([D, sparse.csr_matrix(R), sparse.csr_matrix(Qc)]).tocsr()


def candidates(X, y):
    return {
        "tfidf_style_qwen_pairdiff_v3": TfidfStyleQwenPairDiffV3(),
        "tfidf_style_qwen_rel_v2": TfidfStyleQwenRelV2(),
        "tfidf_style_qwen_ensemble": TfidfStyleQwenEnsemble(),
    }
