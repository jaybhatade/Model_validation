"""Load classification data and fit preprocessing on training rows only."""

import csv

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def read_csv(path, target):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if target not in header or len(header) < 2 or len(set(header)) != len(header):
            raise ValueError("Provide unique CSV headers, a target column, and numeric features.")
        target_index = header.index(target)
        features, labels = [], []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header) or not row[target_index].strip():
                raise ValueError(f"CSV line {reader.line_num} has missing or extra fields.")
            try:
                features.append([float(value) for index, value in enumerate(row)
                                 if index != target_index])
            except ValueError as error:
                raise ValueError(f"CSV line {reader.line_num} needs numeric features.") from error
            labels.append(row[target_index].strip())

    features = np.asarray(features, dtype=float)
    if not features.size or not np.isfinite(features).all():
        raise ValueError("The CSV needs at least one data row and only finite features.")
    return features, np.asarray(labels)


def load_splits(path, target, seed):
    if path is None:
        features, labels = load_digits(return_X_y=True)
    else:
        features, labels = read_csv(path, target)

    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Classification requires at least two classes.")
    train_rows, held_out = train_test_split(
        np.arange(len(labels)), test_size=0.4, stratify=labels, random_state=seed
    )
    validation_rows, test_rows = train_test_split(
        held_out, test_size=0.5, stratify=labels[held_out], random_state=seed
    )
    rows_by_split = (train_rows, validation_rows, test_rows)
    if any(len(np.unique(labels[rows])) != len(classes) for rows in rows_by_split):
        raise ValueError("Each class needs enough rows to appear in all three splits.")

    scaler = StandardScaler().fit(features[train_rows])
    encoder = LabelEncoder().fit(labels[train_rows])
    splits = tuple((scaler.transform(features[rows]), encoder.transform(labels[rows]))
                   for rows in rows_by_split)
    return (*splits, len(classes))
