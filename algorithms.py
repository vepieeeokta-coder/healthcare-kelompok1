import math
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

TARGET_CANDIDATES = ["target", "condition", "num", "heartdisease", "heart_disease", "output"]

def prepare_target(df, target_col=None):
    if target_col is None:
        lookup = {str(c).strip().lower(): c for c in df.columns}
        target_col = next((lookup[x] for x in TARGET_CANDIDATES if x in lookup), None)
    if target_col is None or target_col not in df.columns:
        return None, None
    y = df[target_col].copy()
    numeric = pd.to_numeric(y, errors="coerce")
    if numeric.notna().all() and set(numeric.unique()).issubset({0, 1, 2, 3, 4}):
        y = (numeric > 0).astype(int)
    else:
        y = y.astype(str).str.strip()
    return target_col, y

def entropy(labels):
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum([p * math.log2(p) for p in probs if p > 0]))

def split_info(groups):
    total = sum(len(g) for g in groups)
    if total == 0:
        return 0.0
    vals = []
    for g in groups:
        p = len(g) / total
        if p > 0:
            vals.append(-p * math.log2(p))
    return float(sum(vals))

def c45_best_split(X, y):
    base = entropy(y)
    best = None
    n = len(y)
    for col in X.columns:
        s = X[col]
        # Atribut numerik: cari threshold di titik tengah nilai unik
        vals = pd.to_numeric(s, errors="coerce")
        if vals.notna().all() and vals.nunique() > 1:
            unique = np.sort(vals.unique())
            if len(unique) > 30:
                qs = np.unique(np.quantile(unique, np.linspace(0.05, 0.95, 20)))
                thresholds = (qs[:-1] + qs[1:]) / 2
            else:
                thresholds = (unique[:-1] + unique[1:]) / 2
            for threshold in thresholds:
                mask = vals <= threshold
                left, right = y[mask], y[~mask]
                if len(left) == 0 or len(right) == 0:
                    continue
                gain = base - (len(left)/n)*entropy(left) - (len(right)/n)*entropy(right)
                si = split_info([left, right])
                ratio = gain / si if si else 0
                if best is None or ratio > best["ratio"]:
                    best = {"feature": col, "kind": "numeric", "threshold": float(threshold),
                            "ratio": ratio, "gain": gain}
        else:
            vals_cat = s.astype(str).fillna("__MISSING__")
            groups = [y[vals_cat == v] for v in vals_cat.unique()]
            if len(groups) < 2:
                continue
            weighted = sum((len(g)/n)*entropy(g) for g in groups)
            gain = base - weighted
            si = split_info(groups)
            ratio = gain / si if si else 0
            if best is None or ratio > best["ratio"]:
                best = {"feature": col, "kind": "categorical", "ratio": ratio,
                        "gain": gain}
    return best

def build_c45(X, y, depth=0, max_depth=5, min_samples=5):
    majority = y.mode().iloc[0]
    if y.nunique() == 1 or depth >= max_depth or len(y) < min_samples or X.shape[1] == 0:
        return {"leaf": True, "prediction": majority}
    split = c45_best_split(X, y)
    if split is None or split["gain"] <= 1e-10:
        return {"leaf": True, "prediction": majority}
    col = split["feature"]
    node = {"leaf": False, "feature": col, "kind": split["kind"],
            "majority": majority, "gain_ratio": split["ratio"]}
    if split["kind"] == "numeric":
        threshold = split["threshold"]
        node["threshold"] = threshold
        vals = pd.to_numeric(X[col], errors="coerce")
        left, right = vals <= threshold, vals > threshold
        node["left"] = build_c45(X.loc[left], y.loc[left], depth+1, max_depth, min_samples)
        node["right"] = build_c45(X.loc[right], y.loc[right], depth+1, max_depth, min_samples)
    else:
        node["children"] = {}
        vals = X[col].astype(str).fillna("__MISSING__")
        for value in vals.unique():
            mask = vals == value
            node["children"][value] = build_c45(X.loc[mask], y.loc[mask], depth+1, max_depth, min_samples)
    return node

def predict_one(node, row):
    if node["leaf"]:
        return node["prediction"]
    value = row[node["feature"]]
    if node["kind"] == "numeric":
        try:
            branch = "left" if float(value) <= node["threshold"] else "right"
            child = node[branch]
        except (TypeError, ValueError):
            return node["majority"]
    else:
        child = node["children"].get(str(value), None)
        if child is None:
            return node["majority"]
    return predict_one(child, row)

def tree_to_text(node, indent=0):
    pad = "  " * indent
    if node["leaf"]:
        return pad + f"-> Kelas {node['prediction']}\n"
    if node["kind"] == "numeric":
        s = pad + f"{node['feature']} <= {node['threshold']:.3f} (gain ratio={node['gain_ratio']:.4f})\n"
        s += pad + "  [Ya]\n" + tree_to_text(node["left"], indent+2)
        s += pad + "  [Tidak]\n" + tree_to_text(node["right"], indent+2)
        return s
    s = pad + f"{node['feature']} (gain ratio={node['gain_ratio']:.4f})\n"
    for value, child in node["children"].items():
        s += pad + f"  [{value}]\n" + tree_to_text(child, indent+2)
    return s

def evaluate(y_true, y_pred, labels, n_train, n_test, tree_text=""):
    return {
        "labels": list(labels),
        "cm": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "report": classification_report(y_true, y_pred, labels=labels,
                                        output_dict=True, zero_division=0),
        "n_train": n_train, "n_test": n_test, "tree_text": tree_text
    }

def run_models(df, target_col=None):
    df = df.drop_duplicates().copy()
    target_col, y = prepare_target(df, target_col)
    if target_col is None:
        raise ValueError("Kolom target tidak ditemukan. Gunakan nama target, condition, num, atau output.")
    valid = y.notna()
    df, y = df.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
    # Hilangkan kolom identitas dan administratif ber-cardinality tinggi agar
    # model tidak menghafal nama orang/dokter/rumah sakit atau nomor kamar.
    excluded = {
        "nama", "name", "doctor", "hospital", "room number",
        "date of admission", "discharge date", "patient id", "id"
    }
    drop_cols = [c for c in df.columns if str(c).strip().lower() in excluded]
    X = df.drop(columns=[target_col] + [c for c in drop_cols if c != target_col]).copy()
    if X.empty or y.nunique() < 2:
        raise ValueError("Diperlukan atribut prediktor dan minimal dua kelas target.")
    # Bagi data dengan stratifikasi jika setiap kelas memiliki minimal dua baris.
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    labels = sorted(y.unique(), key=lambda z: str(z))

    # C4.5: isi nilai kosong berdasarkan data training.
    Xtr, Xte = X_train.copy(), X_test.copy()
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(Xtr[col]):
            med = pd.to_numeric(Xtr[col], errors="coerce").median()
            Xtr[col] = pd.to_numeric(Xtr[col], errors="coerce").fillna(med)
            Xte[col] = pd.to_numeric(Xte[col], errors="coerce").fillna(med)
        else:
            mode = Xtr[col].mode()
            fill = mode.iloc[0] if not mode.empty else "Tidak diketahui"
            Xtr[col] = Xtr[col].fillna(fill).astype(str)
            Xte[col] = Xte[col].fillna(fill).astype(str)
    tree = build_c45(Xtr.reset_index(drop=True), y_train.reset_index(drop=True))
    pred_c45 = [predict_one(tree, row) for _, row in Xte.reset_index(drop=True).iterrows()]
    text_tree = tree_to_text(tree)
    r_c45 = evaluate(y_test, pred_c45, labels, len(y_train), len(y_test), text_tree)

    # Naive Bayes: imputasi + one-hot encoding di dalam pipeline.
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), categorical_cols))
    prep = ColumnTransformer(transformers)
    nb = Pipeline([("preprocess", prep), ("model", GaussianNB())])
    nb.fit(X_train, y_train)
    pred_nb = nb.predict(X_test)
    r_nb = evaluate(y_test, pred_nb, labels, len(y_train), len(y_test))
    return {"C4.5": r_c45, "Naive Bayes": r_nb}

def make_interpretation(df, target_col, y):
    lines = []
    lines.append(f"Dataset berisi **{len(df)} baris** dan **{len(df.columns)} kolom**.")
    lines.append(f"Jumlah atribut prediktor adalah **{len(df.columns)-1}**, dengan kolom target **{target_col}**.")
    if y is not None:
        counts = y.value_counts()
        total = counts.sum()
        for cls, count in counts.items():
            lines.append(f"- Kelas **{cls}** berjumlah **{count} data** ({count/total:.1%} dari seluruh data).")
        if len(counts) > 1:
            lines.append("Distribusi kelas menunjukkan " +
                         ("ketidakseimbangan kelas; hal ini perlu diperhatikan saat membaca metrik evaluasi."
                          if counts.max()/counts.min() >= 1.5 else
                          "proporsi kelas yang relatif tidak terlalu timpang."))
    missing = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())
    lines.append(f"Dataset memiliki **{missing} nilai kosong** dan **{dup} baris duplikat**.")
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        col = numeric.var(numeric_only=True).idxmax()
        lines.append(f"Atribut numerik dengan variasi terbesar berdasarkan varians adalah **{col}**. Variasi ini menunjukkan sebaran nilainya lebih lebar dibanding atribut numerik lain, tetapi tidak otomatis berarti atribut tersebut paling berpengaruh.")
    return "\n\n".join(lines)
