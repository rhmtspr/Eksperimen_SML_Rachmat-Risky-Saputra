import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from imblearn.over_sampling import SMOTE
from collections import Counter
from sklearn.preprocessing import StandardScaler


def encode_class(df):
    """Mengubah kolom class dari sring menjadi angka."""

    df["class"] = [0 if i == "GALAXY" else 1 if i == "STAR" else 2 for i in df["class"]]
    return df


def remove_outliers_with_lof(df, n_neighbors=20, threshold=-1.5):
    """
    Deteksi dan menghapus outlier menggunakan local outlier factor (LOF).
    """

    lof = LocalOutlierFactor(n_neighbors=n_neighbors)
    lof.fit(df)

    scores = pd.DataFrame({"score": lof.negative_outlier_factor_}, index=df.index)

    outlier_mask = scores["score"] < threshold
    outlier_indices = scores[outlier_mask].index.tolist()

    print(f"Terdeteksi {len(outlier_indices)} outlier menggunakan LOF")

    clean_df = df.drop(index=outlier_indices)
    return clean_df


def drop_unnecessary_columns(df):
    """
    Menghapus kolom yang tidak relevan untuk training.
    """
    cols_to_drop = [
        "obj_ID",
        "alpha",
        "delta",
        "run_ID",
        "rerun_ID",
        "cam_col",
        "field_ID",
        "fiber_ID",
    ]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    return df


def balance_data(X, y):
    """
    Menyeimbangkan kelas menggunakan SMOTE.
    """
    sm = SMOTE(random_state=42)
    print(f"Original dataset shape: {Counter(y)}")
    X_res, y_res = sm.fit_resample(X, y)
    print(f"Resampled dataset shape: {Counter(y_res)}")
    return X_res, y_res


def scale_data(X_train, X_test):
    """
    Melakukan standard scaling pada fitur numerik.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def preprocess_pipeline(input_path, output_dir):
    """
    Pipeline utama preprocessing dataset stellar.
    """
    print("Memuat data...")
    df = pd.read_csv(input_path)

    print("Encode label class...")
    df = encode_class(df)

    print("Menghapus outlier dengan LOF...")
    clean_df = remove_outliers_with_lof(df, threshold=-1.5)

    print("Menghapus kolom tidak relevan...")
    clean_df = drop_unnecessary_columns(clean_df)

    print("Pisahkan fitur dan target...")
    X = clean_df.drop(["class"], axis=1)
    y = clean_df["class"].values
    feature_names = X.columns

    print("Menyeimbangkan data dengan SMOTE...")
    X_res, y_res = balance_data(X, y)

    print("Membagi data train dan test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.3, random_state=42
    )

    print("Melakukan scaling pada fitur...")
    X_train_scaled, X_test_scaled = scale_data(X_train, X_test)

    pd.DataFrame(X_train_scaled, columns=feature_names).to_csv(
        f"{output_dir}/X_train.csv", index=False
    )
    pd.DataFrame(X_test_scaled, columns=feature_names).to_csv(
        f"{output_dir}/X_test.csv", index=False
    )
    pd.DataFrame(y_train, columns=["class"]).to_csv(
        f"{output_dir}/y_train.csv", index=False
    )
    pd.DataFrame(y_test, columns=["class"]).to_csv(
        f"{output_dir}/y_test.csv", index=False
    )

    print(f"Preprocessing selesai! File disimpan di folder {output_dir}")
