"""Extract batch-level Sri Lankan cube tests from the office workbook.

The source workbook uses one to several physical rows per batch. This script
keeps the source untouched and writes one record per batch/result-age pair.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "office_dataset"
OUTPUT_PATH = Path(__file__).with_name("office_cube_data.csv")


def text(value):
    return "" if value is None else str(value).strip()


def number(value):
    if isinstance(value, (int, float)) and not pd.isna(value):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", text(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def first_value(rows, column):
    for row in rows:
        if column < len(row) and text(row[column]):
            return row[column]
    return None


def find_header(rows):
    for index, row in enumerate(rows[:8]):
        labels = [text(value).lower() for value in row]
        if any("grade" == value for value in labels) and any("results" in value for value in labels):
            return index, labels
    return None, None


def column_index(labels, *needles):
    for index, label in enumerate(labels):
        if all(needle in label for needle in needles):
            return index
    return None


def normalize_grade(value):
    match = re.search(r"C\s*(30|40|50|60|70)", text(value).upper())
    return int(match.group(1)) if match else np.nan


def nominal_age(label, sheet_name):
    match = re.search(r"(7|14|28|56)\s*days?", label, re.I)
    if not match:
        match = re.search(r"(7|14|28|56)\s*days?", sheet_name, re.I)
    return int(match.group(1)) if match else np.nan


def extract_workbook(path):
    workbook = load_workbook(path, data_only=True, read_only=True)
    records = []
    for sheet in workbook.worksheets:
        rows = list(sheet.iter_rows(values_only=True))
        header_index, labels = find_header(rows)
        if labels is None:
            continue

        result_columns = [i for i, label in enumerate(labels) if "results" in label and "mean" not in label]
        if not result_columns:
            continue

        starts = []
        for index, row in enumerate(rows[header_index + 1 :], start=header_index + 1):
            leading = " ".join(text(value) for value in row[:2]).upper()
            if re.search(r"\bDTF\s*\d+", leading):
                starts.append(index)
        starts.append(len(rows))

        indices = {
            "dtf": column_index(labels, "dtf"),
            "drr": column_index(labels, "drr"),
            "element": column_index(labels, "element"),
            "cast": column_index(labels, "cast"),
            "tested": column_index(labels, "test", "date"),
            "age": column_index(labels, "age"),
            "grade": column_index(labels, "grade"),
            "plant": column_index(labels, "plant"),
            "admixture": column_index(labels, "admixture"),
            "cement_type": column_index(labels, "cement type"),
            "cement": column_index(labels, "cement per"),
            "wc": column_index(labels, "wc"),
        }

        for start, end in zip(starts[:-1], starts[1:]):
            group = rows[start:end]
            for result_column in result_columns:
                strengths = [
                    float(row[result_column])
                    for row in group
                    if result_column < len(row)
                    and isinstance(row[result_column], (int, float))
                    and not pd.isna(row[result_column])
                    and 1 <= float(row[result_column]) <= 150
                ]
                if not strengths:
                    continue
                label = labels[result_column]
                age = nominal_age(label, sheet.title)
                reported_age = number(first_value(group, indices["age"])) if indices["age"] is not None else np.nan
                if not pd.isna(reported_age) and 1 <= reported_age <= 120:
                    age = reported_age
                record = {
                    "Source file": path.name,
                    "Sheet": sheet.title,
                    "DTF": text(first_value(group, indices["dtf"])) if indices["dtf"] is not None else "",
                    "DRR": text(first_value(group, indices["drr"])) if indices["drr"] is not None else "",
                    "Element": text(first_value(group, indices["element"])) if indices["element"] is not None else "",
                    "Casted date": first_value(group, indices["cast"]) if indices["cast"] is not None else None,
                    "Tested date": first_value(group, indices["tested"]) if indices["tested"] is not None else None,
                    "Age": age,
                    "Design grade": normalize_grade(first_value(group, indices["grade"])) if indices["grade"] is not None else np.nan,
                    "Plant": text(first_value(group, indices["plant"])) if indices["plant"] is not None else "",
                    "Cement type": text(first_value(group, indices["cement_type"])) if indices["cement_type"] is not None else "",
                    "Cement": number(first_value(group, indices["cement"])) if indices["cement"] is not None else np.nan,
                    "Water cement ratio": number(first_value(group, indices["wc"])) if indices["wc"] is not None else np.nan,
                    "Admixture": " / ".join(dict.fromkeys(text(row[indices["admixture"]]) for row in group if indices["admixture"] is not None and indices["admixture"] < len(row) and text(row[indices["admixture"]]))),
                    "Cube count": len(strengths),
                    "Strength": float(np.mean(strengths)),
                    "Strength SD": float(np.std(strengths, ddof=1)) if len(strengths) > 1 else 0.0,
                }
                records.append(record)
    return pd.DataFrame(records)


def main():
    candidates = sorted(SOURCE_DIR.glob("Cube testing*.xlsx"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one cube-testing workbook, found {len(candidates)}")
    data = extract_workbook(candidates[0])
    data = data.dropna(subset=["Age", "Design grade", "Strength"])
    data = data.loc[data["Age"].between(1, 120) & data["Strength"].between(1, 150)]
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(data)} batch/age records to {OUTPUT_PATH}")
    print(data.groupby(["Design grade", "Age"]).size().to_string())
    print("Cubes represented:", int(data["Cube count"].sum()))


if __name__ == "__main__":
    main()
