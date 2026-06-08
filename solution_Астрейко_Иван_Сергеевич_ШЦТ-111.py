# -*- coding: utf-8 -*-
"""
Полусеместровый контроль №4
Астрейко Иван Сергеевич, ШЦТ-111

Поиск аномально высокой активности респондентов в SoS.
Запуск:
    python solution_Астрейко_Иван_Сергеевич_ШЦТ-111.py

Скрипт читает parquet-файлы из текущей папки, создает output/ и обязательные файлы.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Настройки алгоритма
# -----------------------------
MIN_BRAND_POSITIVE_OBS = 5          # минимум положительных наблюдений для отдельной истории бренда
MIN_BRAND_DAY_RESPONDENTS = 2       # не удаляем бренд-день, если бренд встретился только у 1 респондента
ROBUST_K = 8.0                      # строгость robust-порога median + k * MAD
MIN_SCORE = 1.0                     # daily_ots должен быть выше threshold
MIN_SHARE = 0.35                    # минимальная доля респондента в OTS бренда за день
HIGH_SHARE = 0.70                   # более строгая проверка для редких брендов/малых выборок
MIN_COUNT_ROWS = 2                  # защита от удаления за единичный запрос только из-за веса

SOCIO_COLS = [
    "Пол", "Возраст", "Регион", "Федеральный_округ",
    "Количество_детей", "Занятость", "Доход",
]
RESOURCE_COLS = ["ResourceName", "ResourceType", "Platform", "UseType"]
CATEGORY_COLS = ["CategoryNameDelivery", "Category1", "Category2", "Category3"]


# -----------------------------
# Чтение и подготовка данных
# -----------------------------
def find_input_files(input_dir: str | Path) -> list[str]:
    """Находит исходные part-*.parquet, не захватывая готовые output/ и diagnostic-файлы."""
    input_dir = Path(input_dir)
    files = sorted(glob.glob(str(input_dir / "part-*.parquet")))
    if not files:
        files = sorted(
            f for f in glob.glob(str(input_dir / "*.parquet"))
            if "invalidResp" not in Path(f).name
            and "anomal" not in Path(f).name.lower()
            and "output" not in Path(f).parts
        )
    return files


def read_data(input_dir: str | Path) -> pd.DataFrame:
    files = find_input_files(input_dir)
    if not files:
        raise FileNotFoundError("Не найдены parquet-файлы. Положите исходные part-*.parquet рядом со скриптом.")

    parts = []
    for f in files:
        part = pd.read_parquet(f)
        part["__source_file"] = Path(f).name
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)

    # Убираем полные дубли, если преподаватель/студент случайно положил одинаковые part-файлы дважды.
    cols_without_source = [c for c in df.columns if c != "__source_file"]
    df = df.drop_duplicates(subset=cols_without_source).drop(columns="__source_file")

    # Типы дат и чисел.
    df["researchdate"] = pd.to_datetime(df["researchdate"]).dt.date
    if "Month" in df.columns:
        df["Month"] = pd.to_datetime(df["Month"]).dt.date
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce").fillna(0.0)

    return df


def filter_delivery_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Строки, участвующие в анализе SoS по условию."""
    mask = (
        (df["BrandinDelivery"] == 1)
        & df["CategoryNameDelivery"].notna()
        & (df["CategoryNameDelivery"].astype(str).str.strip() != "")
        & df["BrandID"].notna()
    )
    return df.loc[mask].copy()


# -----------------------------
# Агрегация OTS и поиск аномалий
# -----------------------------
def build_daily_brand_ots(df_delivery: pd.DataFrame) -> pd.DataFrame:
    """
    daily_ots на уровне SubjectID + researchdate + BrandID + CategoryNameDelivery.
    По условию: daily_ots = Weight(i,k) * count_rows(i,j,k).
    """
    group_cols = ["SubjectID", "researchdate", "BrandID", "Brand", "CategoryNameDelivery"]
    agg = (
        df_delivery
        .groupby(group_cols, dropna=False)
        .agg(
            count_rows=("QueryText", "size"),
            Weight=("Weight", "first"),
        )
        .reset_index()
    )
    agg["daily_ots"] = agg["Weight"] * agg["count_rows"]
    return agg


def robust_stats(x: pd.Series) -> pd.Series:
    """Устойчивые статистики для распределения daily_ots внутри бренда-категории."""
    arr = x.dropna().astype(float).to_numpy()
    n = len(arr)
    if n == 0:
        return pd.Series({"n_obs": 0, "median": 0.0, "mad": 0.0, "q95": 0.0, "q99": 0.0})
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return pd.Series({
        "n_obs": n,
        "median": med,
        "mad": mad,
        "q95": float(np.quantile(arr, 0.95)),
        "q99": float(np.quantile(arr, 0.99)),
    })


def detect_anomalies(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Интерпретируемое правило:
    1) считаем историю daily_ots по каждому BrandID + CategoryNameDelivery;
    2) строим устойчивый порог: max(q99, median + ROBUST_K * 1.4826*MAD);
       для малых брендов используем q95 и требуем более высокую долю в бренд-дне;
    3) респондент должен иметь высокий daily_ots относительно порога и заметную долю
       в OTS бренда за этот день.
    """
    brand_cols = ["CategoryNameDelivery", "BrandID"]

    stats = daily.groupby(brand_cols)["daily_ots"].apply(robust_stats).reset_index()
    stats = stats.pivot_table(index=brand_cols, columns="level_2", values="daily_ots", aggfunc="first").reset_index()
    stats.columns.name = None

    # Если MAD = 0, robust-порог не должен схлопываться до медианы.
    robust_part = stats["median"] + ROBUST_K * 1.4826 * stats["mad"]
    quantile_part = np.where(stats["n_obs"] >= 100, stats["q99"], stats["q95"])
    stats["threshold"] = np.maximum(robust_part, quantile_part)

    # Дополнительная защита: порог не ниже 3 медиан и не ниже q95.
    stats["threshold"] = np.maximum(stats["threshold"], stats["median"] * 3.0)
    stats["threshold"] = np.maximum(stats["threshold"], stats["q95"])

    enriched = daily.merge(stats, on=brand_cols, how="left")

    brand_day = (
        daily.groupby(["researchdate", "CategoryNameDelivery", "BrandID"], dropna=False)
        .agg(
            brand_day_ots=("daily_ots", "sum"),
            brand_day_respondents=("SubjectID", "nunique"),
        )
        .reset_index()
    )
    enriched = enriched.merge(brand_day, on=["researchdate", "CategoryNameDelivery", "BrandID"], how="left")
    enriched["share_in_brand_day"] = enriched["daily_ots"] / enriched["brand_day_ots"].replace(0, np.nan)
    enriched["score"] = enriched["daily_ots"] / enriched["threshold"].replace(0, np.nan)

    # Для редких брендов требование к доле выше: иначе статистика слишком шумная.
    share_threshold = np.where(enriched["n_obs"] < MIN_BRAND_POSITIVE_OBS, HIGH_SHARE, MIN_SHARE)
    enriched["share_threshold"] = share_threshold

    cond = (
        (enriched["daily_ots"] > enriched["threshold"] * MIN_SCORE)
        & (enriched["share_in_brand_day"] >= enriched["share_threshold"])
        & (enriched["brand_day_respondents"] >= MIN_BRAND_DAY_RESPONDENTS)
        & (enriched["count_rows"] >= MIN_COUNT_ROWS)
    )

    reasons = enriched.loc[cond].copy()
    reasons["reason"] = (
        "Высокий daily_ots по бренду: daily_ots превышает статистический порог; "
        "доля респондента в OTS бренда за день также высока"
    )

    reason_cols = [
        "SubjectID", "researchdate", "BrandID", "Brand", "CategoryNameDelivery",
        "daily_ots", "score", "threshold", "reason",
    ]
    reasons = reasons[reason_cols].sort_values(["researchdate", "SubjectID", "BrandID"])

    anomalies = (
        reasons[["SubjectID", "researchdate"]]
        .drop_duplicates()
        .sort_values(["researchdate", "SubjectID"])
        .reset_index(drop=True)
    )

    return anomalies, reasons


# -----------------------------
# Пересчет до/после и графики
# -----------------------------
def mark_clean_rows(df_delivery: pd.DataFrame, anomalies: pd.DataFrame) -> pd.DataFrame:
    keys = anomalies.copy()
    keys["is_anomaly_day"] = True
    out = df_delivery.merge(keys, on=["SubjectID", "researchdate"], how="left")
    out["is_anomaly_day"] = out["is_anomaly_day"].fillna(False)
    out["row_ots"] = out["Weight"]
    return out


def ensure_dirs(output_dir: str | Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, plots_dir


def plot_total_ots_before_after(marked: pd.DataFrame, plots_dir: Path) -> None:
    before = marked.groupby("researchdate")["row_ots"].sum()
    after = marked.loc[~marked["is_anomaly_day"]].groupby("researchdate")["row_ots"].sum()
    comp = pd.concat([before.rename("before"), after.rename("after")], axis=1).fillna(0).reset_index()

    plt.figure(figsize=(14, 6))
    plt.plot(comp["researchdate"].astype(str), comp["before"], marker="o", label="OTS_before")
    plt.plot(comp["researchdate"].astype(str), comp["after"], marker="o", label="OTS_after")
    plt.title("Изменение ежедневного OTS до и после удаления аномалий")
    plt.xlabel("Дата")
    plt.ylabel("OTS")
    plt.xticks(rotation=45)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "total_ots_before_after.png", dpi=150)
    plt.close()


def plot_category_ots_change(marked: pd.DataFrame, plots_dir: Path) -> None:
    before = marked.groupby("CategoryNameDelivery")["row_ots"].sum()
    after = marked.loc[~marked["is_anomaly_day"]].groupby("CategoryNameDelivery")["row_ots"].sum()
    comp = pd.concat([before.rename("before"), after.rename("after")], axis=1).fillna(0)
    comp["change_pct"] = np.where(comp["before"] > 0, (comp["after"] / comp["before"] - 1.0) * 100.0, 0.0)
    comp = comp.sort_values("change_pct")

    plt.figure(figsize=(max(12, len(comp) * 0.45), 7))
    plt.bar(comp.index.astype(str), comp["change_pct"])
    plt.axhline(0, linewidth=1)
    plt.title("Изменение суммарного OTS по CategoryNameDelivery после очистки, %")
    plt.xlabel("Категория")
    plt.ylabel("Изменение OTS, %")
    plt.xticks(rotation=90)
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(plots_dir / "category_ots_change.png", dpi=150)
    plt.close()


def plot_daily_anomaly_count(anomalies: pd.DataFrame, plots_dir: Path) -> None:
    cnt = anomalies.groupby("researchdate")["SubjectID"].nunique().sort_index()
    plt.figure(figsize=(14, 5))
    plt.bar(cnt.index.astype(str), cnt.values)
    plt.title("Количество аномальных респондентов по дням")
    plt.xlabel("Дата")
    plt.ylabel("Количество респондентов")
    plt.xticks(rotation=45)
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(plots_dir / "daily_anomaly_count.png", dpi=150)
    plt.close()


def make_required_plots(marked: pd.DataFrame, anomalies: pd.DataFrame, plots_dir: Path) -> None:
    plot_total_ots_before_after(marked, plots_dir)
    plot_category_ots_change(marked, plots_dir)
    plot_daily_anomaly_count(anomalies, plots_dir)


# -----------------------------
# Дополнительные аналитические возможности
# -----------------------------
def before_after_by_dimension(marked: pd.DataFrame, column: str) -> pd.DataFrame:
    """Таблица OTS до/после по любому разрезу."""
    if column not in marked.columns:
        raise ValueError(f"Нет столбца {column}")
    before = marked.groupby(column, dropna=False)["row_ots"].sum()
    after = marked.loc[~marked["is_anomaly_day"]].groupby(column, dropna=False)["row_ots"].sum()
    comp = pd.concat([before.rename("ots_before"), after.rename("ots_after")], axis=1).fillna(0)
    comp["change_pct"] = np.where(comp["ots_before"] > 0, (comp["ots_after"] / comp["ots_before"] - 1) * 100, 0)
    return comp.reset_index().sort_values("change_pct")


def plot_before_after_by_dimension(marked: pd.DataFrame, column: str, output_path: str | Path) -> None:
    comp = before_after_by_dimension(marked, column)
    labels = comp[column].astype(str)
    x = np.arange(len(comp))
    width = 0.4
    plt.figure(figsize=(max(10, len(comp) * 0.45), 6))
    plt.bar(x - width / 2, comp["ots_before"], width, label="before")
    plt.bar(x + width / 2, comp["ots_after"], width, label="after")
    plt.title(f"OTS до/после по {column}")
    plt.xlabel(column)
    plt.ylabel("OTS")
    plt.xticks(x, labels, rotation=90)
    plt.legend()
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def get_queries_for_anomaly(df: pd.DataFrame, subject_id, researchdate) -> pd.DataFrame:
    """QueryText выбранного аномального респондента за выбранный день."""
    date_value = pd.to_datetime(researchdate).date()
    cols = [
        "SubjectID", "researchdate", "Start", "QueryText", "BrandID", "Brand",
        "CategoryNameDelivery", "ResourceName", "ResourceType", "Platform", "UseType", "Weight",
    ]
    cols = [c for c in cols if c in df.columns]
    return df.loc[(df["SubjectID"] == subject_id) & (df["researchdate"] == date_value), cols].sort_values(
        [c for c in ["Start", "Brand", "QueryText"] if c in cols]
    )


def plot_brand_daily_ots_before_after(marked: pd.DataFrame, brand_id, output_path: str | Path) -> None:
    """График OTS по дням для выбранного бренда до и после очистки."""
    brand = marked.loc[marked["BrandID"].astype(str) == str(brand_id)].copy()
    if brand.empty:
        raise ValueError(f"Бренд {brand_id} не найден")
    before = brand.groupby("researchdate")["row_ots"].sum()
    after = brand.loc[~brand["is_anomaly_day"]].groupby("researchdate")["row_ots"].sum()
    comp = pd.concat([before.rename("before"), after.rename("after")], axis=1).fillna(0).reset_index()

    plt.figure(figsize=(14, 5))
    plt.plot(comp["researchdate"].astype(str), comp["before"], marker="o", label="before")
    plt.plot(comp["researchdate"].astype(str), comp["after"], marker="o", label="after")
    plt.title(f"OTS по дням для BrandID={brand_id} до/после очистки")
    plt.xlabel("Дата")
    plt.ylabel("OTS")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# -----------------------------
# Запись результатов
# -----------------------------
def save_outputs(
    df: pd.DataFrame,
    df_delivery: pd.DataFrame,
    anomalies: pd.DataFrame,
    reasons: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    output_dir, plots_dir = ensure_dirs(output_dir)

    anomalies.to_csv(output_dir / "anomalies.csv", index=False, encoding="utf-8-sig")
    reasons.to_csv(output_dir / "anomaly_reasons.csv", index=False, encoding="utf-8-sig")

    marked = mark_clean_rows(df_delivery, anomalies)
    make_required_plots(marked, anomalies, plots_dir)

    # Дополнительные примеры аналитики, чтобы функции были проверяемы без переписывания кода.
    extra_dir = plots_dir / "extra"
    extra_dir.mkdir(exist_ok=True)
    for col in ["Пол", "Возраст", "ResourceType", "Platform", "CategoryNameDelivery"]:
        if col in marked.columns:
            plot_before_after_by_dimension(marked, col, extra_dir / f"before_after_{col}.png")

    # Если есть хотя бы одна аномалия, сохраним QueryText для первой пары и график бренда-триггера.
    if not reasons.empty:
        first = reasons.iloc[0]
        q = get_queries_for_anomaly(df, first["SubjectID"], first["researchdate"])
        q.to_csv(output_dir / "example_anomaly_queries.csv", index=False, encoding="utf-8-sig")
        plot_brand_daily_ots_before_after(marked, first["BrandID"], extra_dir / "example_brand_daily_ots_before_after.png")


def print_diagnostics(df: pd.DataFrame, df_delivery: pd.DataFrame, anomalies: pd.DataFrame, reasons: pd.DataFrame) -> None:
    total_resp = df_delivery["SubjectID"].nunique()
    anomal_resp = anomalies["SubjectID"].nunique() if not anomalies.empty else 0
    print("Готово.")
    print(f"Строк в исходных данных: {len(df):,}")
    print(f"Строк в анализе BrandinDelivery=1: {len(df_delivery):,}")
    print(f"Уникальных аномальных пар SubjectID-date: {len(anomalies):,}")
    print(f"Уникальных аномальных респондентов: {anomal_resp:,} из {total_resp:,}")
    print(f"Строк-причин в anomaly_reasons.csv: {len(reasons):,}")


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск аномальных респондентов SoS")
    parser.add_argument("--input-dir", default=".", help="Папка с parquet-файлами, по умолчанию текущая")
    parser.add_argument("--output-dir", default="output", help="Папка для результатов")
    args = parser.parse_args()

    df = read_data(args.input_dir)
    df_delivery = filter_delivery_rows(df)
    daily = build_daily_brand_ots(df_delivery)
    anomalies, reasons = detect_anomalies(daily)
    save_outputs(df, df_delivery, anomalies, reasons, args.output_dir)
    print_diagnostics(df, df_delivery, anomalies, reasons)


if __name__ == "__main__":
    main()
