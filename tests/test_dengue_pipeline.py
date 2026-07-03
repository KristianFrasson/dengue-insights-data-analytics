import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dengue_pipeline import (
    IBGEIndicator,
    InfoDengueWeekly,
    Municipality,
    WeatherDaily,
    add_dry_streaks,
    add_lag_features,
    build_final_dataset,
    calculate_aligned_cutoffs,
    calculate_percentage,
    calculate_urban_indices,
    common_latest_week_start_by_city,
    enriched_numeric_features,
    explanatory_numeric_features,
    latest_complete_weather_date,
    leakage_feature_names,
    memory_feature_names,
    parse_category_percentages,
    parse_household_precarity,
    parse_sanitation_percentage,
    parse_sidra_variables,
    prepare_database,
    remove_leakage_features,
    week_end_from_start,
    week_start_sunday,
)


def test_week_start_sunday_keeps_sunday_and_moves_weekdays_back() -> None:
    assert week_start_sunday("2024-01-07") == date(2024, 1, 7)
    assert week_start_sunday("2024-01-10") == date(2024, 1, 7)
    assert week_start_sunday("2024-01-13") == date(2024, 1, 7)


def test_common_latest_week_start_uses_limiting_city() -> None:
    frame = pd.DataFrame(
        {
            "ibge_code": [1, 1, 2, 2, 3, 3],
            "week_start": [
                date(2026, 6, 14),
                date(2026, 6, 21),
                date(2026, 6, 7),
                date(2026, 6, 14),
                date(2026, 6, 14),
                date(2026, 6, 21),
            ],
        }
    )

    assert common_latest_week_start_by_city(frame) == date(2026, 6, 14)


def test_aligned_cutoffs_respect_weather_complete_week() -> None:
    aligned = calculate_aligned_cutoffs(
        latest_info_week_start=date(2026, 6, 21),
        latest_weather_date=date(2026, 7, 1),
    )
    incomplete = calculate_aligned_cutoffs(
        latest_info_week_start=date(2026, 6, 21),
        latest_weather_date=date(2026, 6, 25),
    )

    assert aligned["analysis_cutoff_week_start"] == date(2026, 6, 21)
    assert aligned["analysis_cutoff_week_end"] == date(2026, 6, 27)
    assert aligned["training_cutoff_week_start"] == date(2026, 6, 14)
    assert incomplete["analysis_cutoff_week_start"] == date(2026, 6, 14)
    assert incomplete["training_cutoff_week_start"] == date(2026, 6, 7)
    assert week_end_from_start(date(2026, 6, 21)) == date(2026, 6, 27)


def test_latest_complete_weather_date_uses_previous_day() -> None:
    assert latest_complete_weather_date(date(2026, 7, 2)) == date(2026, 7, 1)


def test_calculate_percentage_and_sidra_sanitation_parser() -> None:
    assert calculate_percentage(25, 100) == 25
    assert np.isnan(calculate_percentage(10, 0))

    frame = pd.DataFrame(
        [
            {"D1C": "3304557", "D4C": "10972", "V": "100"},
            {"D1C": "3304557", "D4C": "72120", "V": "70"},
            {"D1C": "3304557", "D4C": "72121", "V": "20"},
        ]
    )

    percentages = parse_sanitation_percentage(
        frame,
        total_category="10972",
        numerator_categories={"72120", "72121"},
    )

    assert percentages[3304557] == 90


def test_new_sidra_parsers_build_urban_and_social_indexers() -> None:
    variable_frame = pd.DataFrame(
        [
            {"D1C": "3304557", "D2C": "12747", "V": "400,0"},
            {"D1C": "3304557", "D2C": "12749", "V": "500,0"},
            {"D1C": "3304557", "D2C": "10613", "V": "38,5"},
        ]
    )
    parsed = parse_sidra_variables(
        variable_frame,
        {
            "12747": "dense_urban_area_km2",
            "12749": "urbanized_area_km2",
            "10613": "median_age",
        },
    )
    parsed[3304557]["population"] = 6000000
    urban = calculate_urban_indices(parsed[3304557])

    assert urban["urban_density"] == 12000
    assert urban["dense_urban_share"] == 80
    assert urban["median_age"] == 38.5


def test_new_sidra_parsers_extract_bueiro_and_household_precarity() -> None:
    bueiro_frame = pd.DataFrame(
        [
            {"D1C": "3304557", "D5C": "72250", "V": "64,2"},
            {"D1C": "3304557", "D5C": "72251", "V": "35,8"},
        ]
    )
    bueiro = parse_category_percentages(
        bueiro_frame,
        category_column="D5C",
        category_map={
            "72250": "pct_bueiro_exists",
            "72251": "pct_no_bueiro",
        },
    )

    precarity_frame = pd.DataFrame(
        [
            {"D1C": "3304557", "D4C": "73831", "D5C": "46292", "D6C": "10972", "V": "4"},
            {"D1C": "3304557", "D4C": "73829", "D5C": "73826", "D6C": "10972", "V": "8"},
            {"D1C": "3304557", "D4C": "73829", "D5C": "46292", "D6C": "73828", "V": "2"},
        ]
    )
    precarity = parse_household_precarity(precarity_frame)

    assert bueiro[3304557]["pct_bueiro_exists"] == 64.2
    assert bueiro[3304557]["pct_no_bueiro"] == 35.8
    assert precarity[3304557]["pct_water_inadequate"] == 4
    assert precarity[3304557]["pct_sewage_inadequate"] == 8
    assert precarity[3304557]["pct_trash_inadequate"] == 2
    assert np.isclose(precarity[3304557]["household_precarity_index"], 14 / 3)


def test_add_dry_streaks_counts_consecutive_dry_days_by_city() -> None:
    weather = pd.DataFrame(
        {
            "ibge_code": [1, 1, 1, 1, 1, 1],
            "weather_date": pd.date_range("2024-01-01", periods=6),
            "rain_mm": [0.0, 0.5, 2.0, 0.0, 0.0, 0.0],
        }
    )

    result = add_dry_streaks(weather)

    assert result["dry_streak"].tolist() == [1, 2, 0, 1, 2, 3]


def test_add_lag_features_creates_weather_and_epidemiological_lags() -> None:
    frame = pd.DataFrame(
        {
            "ibge_code": [1, 1, 1, 1, 1],
            "week_start": pd.date_range("2024-01-07", periods=5, freq="7D"),
            "rain_mm": [10, 20, 30, 40, 50],
            "temp_mean_c": [24, 25, 26, 27, 28],
            "humidity_mean_pct": [70, 71, 72, 73, 74],
            "dry_days_week": [1, 2, 3, 4, 5],
            "max_dry_streak_week": [1, 2, 3, 4, 5],
            "precipitation_hours": [2, 3, 4, 5, 6],
            "casos": [5, 8, 13, 21, 34],
            "Rt": [1.1, 1.2, 1.3, 1.4, 1.5],
            "inc100k": [2, 3, 4, 5, 6],
            "p_rt1": [0.6, 0.7, 0.8, 0.9, 1.0],
            "nivel": [1, 1, 2, 2, 3],
            "receptivo": [0, 1, 1, 1, 1],
            "transmissao": [0, 0, 1, 1, 1],
            "nivel_inc": [0, 1, 1, 2, 2],
            "casprov": [4, 7, 12, 20, 30],
        }
    )

    result = add_lag_features(frame)

    assert result.loc[3, "rain_mm_lag_2"] == 20
    assert result.loc[4, "casos_lag_1"] == 21
    assert result.loc[2, "Rt_lag_1"] == 1.2
    assert result.loc[2, "p_rt1_lag_1"] == 0.7
    assert result.loc[2, "rain_sum_2w"] == 50
    assert result.loc[2, "hot_wet_index"] == 25 * 50
    assert result.loc[2, "dry_then_rain_index"] == 2 * 30
    assert result.loc[1, "casos_next_week"] == 13
    assert "season_sin" in result.columns


def test_casos_next_week_is_created_by_city_without_mixing_capitals() -> None:
    frame = pd.DataFrame(
        {
            "ibge_code": [1, 2, 1, 2],
            "week_start": pd.to_datetime(
                ["2024-01-07", "2024-01-07", "2024-01-14", "2024-01-14"]
            ),
            "rain_mm": [1, 1, 2, 2],
            "casos": [10, 100, 20, 200],
        }
    )

    result = add_lag_features(frame).sort_values(["ibge_code", "week_start"]).reset_index(drop=True)

    assert result.loc[0, "casos_next_week"] == 20
    assert result.loc[1, "casos_next_week"] != 100
    assert result.loc[2, "casos_next_week"] == 200


def test_model_feature_sets_do_not_include_same_week_infodengue_leakage() -> None:
    enriched = remove_leakage_features(enriched_numeric_features())
    explanatory = explanatory_numeric_features()

    for feature in leakage_feature_names():
        assert feature not in enriched
        assert feature not in explanatory

    assert "casos_lag_1" in enriched
    assert memory_feature_names().isdisjoint(explanatory)


def test_sqlite_primary_keys_prevent_duplicate_weekly_records() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    prepare_database(engine)
    SessionLocal = sessionmaker(bind=engine, future=True)

    with SessionLocal() as session:
        record = InfoDengueWeekly(
            ibge_code=3304557,
            se=202401,
            week_start=date(2024, 1, 7),
            casos=10,
        )
        session.merge(record)
        session.merge(
            InfoDengueWeekly(
                ibge_code=3304557,
                se=202401,
                week_start=date(2024, 1, 7),
                casos=20,
            )
        )
        session.commit()

        rows = session.query(InfoDengueWeekly).all()

    assert len(rows) == 1
    assert rows[0].casos == 20


def test_build_final_dataset_joins_tables_and_keeps_lags() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    prepare_database(engine)
    SessionLocal = sessionmaker(bind=engine, future=True)

    with SessionLocal() as session:
        session.merge(
            Municipality(
                ibge_code=3304557,
                municipio="Rio de Janeiro",
                uf="RJ",
                latitude=-22.9,
                longitude=-43.1,
            )
        )
        session.merge(
            IBGEIndicator(
                ibge_code=3304557,
                population=6000000,
                area_km2=1200,
                density_per_km2=5000,
                pct_esgoto_rede=80,
                pct_lixo_coletado=95,
                dense_urban_area_km2=400,
                urbanized_area_km2=500,
                urban_density=12000,
                dense_urban_share=80,
                aging_index_60=50,
                median_age=38,
                sex_ratio=92,
                mean_schooling_25_plus=10,
                pct_bueiro_exists=65,
                pct_water_inadequate=4,
                pct_sewage_inadequate=8,
                pct_trash_inadequate=2,
                household_precarity_index=14 / 3,
                pct_favela_residents=20,
            )
        )

        for index, week in enumerate(pd.date_range("2024-01-07", periods=5, freq="7D"), start=1):
            session.merge(
                InfoDengueWeekly(
                    ibge_code=3304557,
                    se=202400 + index,
                    week_start=week.date(),
                    casos=float(index * 10),
                    casos_est=float(index * 10),
                    rt=1.0 + index / 10,
                    p_rt1=0.8,
                    inc100k=float(index),
                    nivel=2,
                    receptivo=1,
                    transmissao=1,
                    nivel_inc=2,
                    casprov=float(index * 9),
                )
            )
            session.merge(
                WeatherDaily(
                    ibge_code=3304557,
                    weather_date=week.date(),
                    temp_mean_c=25 + index,
                    temp_max_c=30 + index,
                    temp_min_c=20 + index,
                    humidity_mean_pct=70 + index,
                    rain_mm=float(index),
                    precipitation_hours=float(index),
                )
            )
        session.commit()

    dataset = build_final_dataset(engine, export_path=None)

    assert len(dataset) == 5
    assert "pct_esgoto_rede" in dataset.columns
    assert "urban_density" in dataset.columns
    assert "rain_mm_lag_1" in dataset.columns
    assert "casos_next_week" in dataset.columns
    assert dataset.loc[1, "rain_mm_lag_1"] == 1.0
    assert dataset.loc[1, "casos_lag_1"] == 10.0
    assert dataset.loc[0, "casos_next_week"] == 20.0
