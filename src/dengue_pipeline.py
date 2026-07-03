# ruff: noqa: I001

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from matplotlib.lines import Line2D
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sqlalchemy import Column, Date, DateTime, Float, Integer, String, Text, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
SLIDES_DIR = REPORTS_DIR / "slides"
DATABASE_PATH = DATA_DIR / "dengue.db"
FINAL_DATASET_PATH = PROCESSED_DIR / "dengue_dataset_final.csv"
PIPELINE_SUMMARY_PATH = TABLES_DIR / "pipeline_summary.json"

DEFAULT_START_YEAR = 2022
DEFAULT_END_YEAR = 2026
DISEASE = "dengue"

INFO_DENGUE_ALERTCITY_URL = "https://info.dengue.mat.br/api/alertcity"
SIDRA_VALUES_URL = "https://apisidra.ibge.gov.br/values"
IBGE_MALHAS_URL = "https://servicodados.ibge.gov.br/api/v3/malhas"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

Base = declarative_base()


CAPITALS = [
    {"ibge_code": 1200401, "municipio": "Rio Branco", "uf": "AC"},
    {"ibge_code": 2704302, "municipio": "Maceio", "uf": "AL"},
    {"ibge_code": 1302603, "municipio": "Manaus", "uf": "AM"},
    {"ibge_code": 1600303, "municipio": "Macapa", "uf": "AP"},
    {"ibge_code": 2927408, "municipio": "Salvador", "uf": "BA"},
    {"ibge_code": 2304400, "municipio": "Fortaleza", "uf": "CE"},
    {"ibge_code": 5300108, "municipio": "Brasilia", "uf": "DF"},
    {"ibge_code": 3205309, "municipio": "Vitoria", "uf": "ES"},
    {"ibge_code": 5208707, "municipio": "Goiania", "uf": "GO"},
    {"ibge_code": 2111300, "municipio": "Sao Luis", "uf": "MA"},
    {"ibge_code": 5103403, "municipio": "Cuiaba", "uf": "MT"},
    {"ibge_code": 5002704, "municipio": "Campo Grande", "uf": "MS"},
    {"ibge_code": 3106200, "municipio": "Belo Horizonte", "uf": "MG"},
    {"ibge_code": 1501402, "municipio": "Belem", "uf": "PA"},
    {"ibge_code": 2507507, "municipio": "Joao Pessoa", "uf": "PB"},
    {"ibge_code": 4106902, "municipio": "Curitiba", "uf": "PR"},
    {"ibge_code": 2611606, "municipio": "Recife", "uf": "PE"},
    {"ibge_code": 2211001, "municipio": "Teresina", "uf": "PI"},
    {"ibge_code": 3304557, "municipio": "Rio de Janeiro", "uf": "RJ"},
    {"ibge_code": 2408102, "municipio": "Natal", "uf": "RN"},
    {"ibge_code": 4314902, "municipio": "Porto Alegre", "uf": "RS"},
    {"ibge_code": 1100205, "municipio": "Porto Velho", "uf": "RO"},
    {"ibge_code": 1400100, "municipio": "Boa Vista", "uf": "RR"},
    {"ibge_code": 4205407, "municipio": "Florianopolis", "uf": "SC"},
    {"ibge_code": 3550308, "municipio": "Sao Paulo", "uf": "SP"},
    {"ibge_code": 2800308, "municipio": "Aracaju", "uf": "SE"},
    {"ibge_code": 1721000, "municipio": "Palmas", "uf": "TO"},
]

CAPITAL_FALLBACK_COORDS = {
    1200401: (-9.97499, -67.8243),
    2704302: (-9.66599, -35.735),
    1302603: (-3.11903, -60.0217),
    1600303: (0.034934, -51.0694),
    2927408: (-12.9777, -38.5016),
    2304400: (-3.73186, -38.5267),
    5300108: (-15.7939, -47.8828),
    3205309: (-20.3155, -40.3128),
    5208707: (-16.6869, -49.2648),
    2111300: (-2.53073, -44.3068),
    5103403: (-15.601, -56.0974),
    5002704: (-20.4697, -54.6201),
    3106200: (-19.9167, -43.9345),
    1501402: (-1.45583, -48.5044),
    2507507: (-7.1195, -34.845),
    4106902: (-25.4284, -49.2733),
    2611606: (-8.04756, -34.877),
    2211001: (-5.09194, -42.8034),
    3304557: (-22.9068, -43.1729),
    2408102: (-5.79448, -35.211),
    4314902: (-30.0346, -51.2177),
    1100205: (-8.76077, -63.8999),
    1400100: (2.82384, -60.6753),
    4205407: (-27.5949, -48.5482),
    3550308: (-23.5505, -46.6333),
    2800308: (-10.9472, -37.0731),
    1721000: (-10.184, -48.3336),
}

REGION_BY_UF = {
    "AC": "Norte",
    "AP": "Norte",
    "AM": "Norte",
    "PA": "Norte",
    "RO": "Norte",
    "RR": "Norte",
    "TO": "Norte",
    "AL": "Nordeste",
    "BA": "Nordeste",
    "CE": "Nordeste",
    "MA": "Nordeste",
    "PB": "Nordeste",
    "PE": "Nordeste",
    "PI": "Nordeste",
    "RN": "Nordeste",
    "SE": "Nordeste",
    "DF": "Centro-Oeste",
    "GO": "Centro-Oeste",
    "MS": "Centro-Oeste",
    "MT": "Centro-Oeste",
    "ES": "Sudeste",
    "MG": "Sudeste",
    "RJ": "Sudeste",
    "SP": "Sudeste",
    "PR": "Sul",
    "RS": "Sul",
    "SC": "Sul",
}

CHART_TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

COLOR_FAMILIES = {
    "blue": {"base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"},
    "gold": {"base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"},
    "orange": {"base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"},
    "olive": {"base": "#A3D576", "mid": "#71B436", "dark": "#386411"},
    "pink": {"base": "#F390CA", "mid": "#BD569B", "dark": "#8A3A6F"},
}

REGION_PALETTE = {
    "Norte": COLOR_FAMILIES["olive"]["mid"],
    "Nordeste": COLOR_FAMILIES["gold"]["mid"],
    "Centro-Oeste": COLOR_FAMILIES["orange"]["mid"],
    "Sudeste": COLOR_FAMILIES["blue"]["mid"],
    "Sul": COLOR_FAMILIES["pink"]["mid"],
}

SCENARIO_LABELS = {
    "Baseline atual": "Baseline atual",
    "Operacional enriquecido": "Operacional enriquecido",
    "Explicativo sem memoria forte": "Explicativo sem memória forte",
}

FAMILY_LABELS = {
    "memoria_epidemiologica": "Memória epidemiológica",
    "clima": "Clima",
    "pressao_urbana": "Pressão urbana",
    "vulnerabilidade_social": "Vulnerabilidade social",
    "saneamento_e_entorno": "Saneamento e entorno",
    "outros": "Outros",
}


class ApiPayload(Base):
    __tablename__ = "api_payloads"

    payload_hash = Column(String(64), primary_key=True)
    source = Column(String(80), nullable=False)
    url = Column(Text, nullable=False)
    payload_json = Column(Text, nullable=False)
    collected_at = Column(DateTime, nullable=False)


class Municipality(Base):
    __tablename__ = "municipios"

    ibge_code = Column(Integer, primary_key=True)
    municipio = Column(String(120), nullable=False)
    uf = Column(String(2), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)


class InfoDengueWeekly(Base):
    __tablename__ = "infodengue_weekly"

    ibge_code = Column(Integer, primary_key=True)
    se = Column(Integer, primary_key=True)
    week_start = Column(Date, nullable=False)
    casos = Column(Float)
    casos_est = Column(Float)
    rt = Column(Float)
    p_rt1 = Column(Float)
    inc100k = Column(Float)
    nivel = Column(Integer)
    receptivo = Column(Float)
    transmissao = Column(Float)
    nivel_inc = Column(Float)
    casprov = Column(Float)


class IBGEIndicator(Base):
    __tablename__ = "ibge_indicators"

    ibge_code = Column(Integer, primary_key=True)
    population = Column(Float)
    area_km2 = Column(Float)
    density_per_km2 = Column(Float)
    pct_esgoto_rede = Column(Float)
    pct_lixo_coletado = Column(Float)
    dense_urban_area_km2 = Column(Float)
    low_density_urban_area_km2 = Column(Float)
    urbanized_area_km2 = Column(Float)
    urban_lot_empty_km2 = Column(Float)
    mapped_area_km2 = Column(Float)
    urban_density = Column(Float)
    dense_urban_share = Column(Float)
    aging_index_60 = Column(Float)
    median_age = Column(Float)
    sex_ratio = Column(Float)
    mean_schooling_25_plus = Column(Float)
    entorno_coverage_pct = Column(Float)
    pct_bueiro_exists = Column(Float)
    pct_no_bueiro = Column(Float)
    pct_water_inadequate = Column(Float)
    pct_sewage_inadequate = Column(Float)
    pct_trash_inadequate = Column(Float)
    household_precarity_index = Column(Float)
    pct_favela_residents = Column(Float)


class WeatherDaily(Base):
    __tablename__ = "weather_daily"

    ibge_code = Column(Integer, primary_key=True)
    weather_date = Column(Date, primary_key=True)
    temp_mean_c = Column(Float)
    temp_max_c = Column(Float)
    temp_min_c = Column(Float)
    humidity_mean_pct = Column(Float)
    rain_mm = Column(Float)
    precipitation_hours = Column(Float)


def ensure_project_dirs() -> None:
    for folder in [DATA_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, TABLES_DIR, SLIDES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def create_database_engine(database_url: str | None = None) -> Engine:
    load_dotenv(ROOT_DIR / ".env")
    ensure_project_dirs()
    default_url = f"sqlite:///{DATABASE_PATH.as_posix()}"
    resolved_url = database_url or os.getenv("DATABASE_URL") or default_url
    return create_engine(resolved_url, future=True)


def prepare_database(engine: Engine, reset: bool = False) -> None:
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def to_float(value: Any) -> float:
    if value in (None, "", "-", "...", "X"):
        return float("nan")
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return float("nan")


def safe_int(value: Any) -> int | None:
    if value in (None, "", "-", "..."):
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def calculate_percentage(numerator: float, denominator: float) -> float:
    if pd.isna(numerator) or pd.isna(denominator) or denominator <= 0:
        return float("nan")
    return (numerator / denominator) * 100


def week_start_sunday(value: date | datetime | str | pd.Timestamp) -> date:
    parsed = pd.to_datetime(value).date()
    days_since_sunday = (parsed.weekday() + 1) % 7
    return parsed - timedelta(days=days_since_sunday)


def parse_infodengue_week_start(value: Any) -> date:
    if isinstance(value, int | float) and not pd.isna(value):
        return pd.to_datetime(value, unit="ms").date()
    return pd.to_datetime(value).date()


def week_end_from_start(week_start: date) -> date:
    return week_start + timedelta(days=6)


def latest_complete_weather_date(today: date | None = None) -> date:
    reference_day = today or date.today()
    return reference_day - timedelta(days=1)


def align_week_to_weather_availability(
    latest_info_week_start: date,
    latest_weather_date: date,
) -> date:
    aligned_week = latest_info_week_start
    while week_end_from_start(aligned_week) > latest_weather_date:
        aligned_week -= timedelta(days=7)
    return aligned_week


def calculate_aligned_cutoffs(
    latest_info_week_start: date,
    latest_weather_date: date,
) -> dict[str, date]:
    analysis_cutoff = align_week_to_weather_availability(
        latest_info_week_start,
        latest_weather_date,
    )
    return {
        "analysis_cutoff_week_start": analysis_cutoff,
        "analysis_cutoff_week_end": week_end_from_start(analysis_cutoff),
        "training_cutoff_week_start": analysis_cutoff - timedelta(days=7),
        "latest_weather_available_date": latest_weather_date,
    }


def common_latest_week_start_by_city(frame: pd.DataFrame) -> date:
    if frame.empty:
        raise RuntimeError("Nao ha linhas InfoDengue para calcular o corte temporal.")
    required_columns = {"ibge_code", "week_start"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise RuntimeError(f"Colunas ausentes para calcular corte temporal: {missing_columns}.")
    normalized = frame[list(required_columns)].dropna().copy()
    normalized["week_start"] = pd.to_datetime(normalized["week_start"]).dt.date
    max_by_city = normalized.groupby("ibge_code")["week_start"].max()
    if max_by_city.empty:
        raise RuntimeError("Nao ha semanas validas por municipio na InfoDengue.")
    return min(max_by_city)


def format_date_br(value: date | pd.Timestamp | str) -> str:
    parsed = pd.to_datetime(value).date()
    return parsed.strftime("%d/%m/%Y")


def dataset_period_label(dataset: pd.DataFrame) -> str:
    weeks = pd.to_datetime(dataset["week_start"]).dropna()
    if weeks.empty:
        return "periodo sem semanas validas"
    start_year = int(weeks.dt.year.min())
    end_date = weeks.max().date()
    partial_suffix = " parcial" if end_date.year == DEFAULT_END_YEAR else ""
    return f"{start_year}-{end_date.year}{partial_suffix} (ate {format_date_br(end_date)})"


def payload_to_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def save_api_payload(session: Session, source: str, url: str, payload: Any) -> None:
    payload_json = payload_to_text(payload)
    payload_hash = hashlib.sha256(f"{source}|{url}|{payload_json}".encode()).hexdigest()
    session.merge(
        ApiPayload(
            payload_hash=payload_hash,
            source=source,
            url=url,
            payload_json=payload_json,
            collected_at=datetime.now(UTC).replace(tzinfo=None),
        )
    )


def request_json(
    session: Session,
    source: str,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 45,
    retries: int = 3,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            payload = response.json()
            save_api_payload(session, source, response.url, payload)
            return payload
        except requests.RequestException as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2**attempt)
                continue
    raise RuntimeError(f"Falha ao consultar {source}: {url}") from last_error


def iter_coordinate_pairs(value: Any):
    if isinstance(value, list):
        if (
            len(value) >= 2
            and isinstance(value[0], int | float)
            and isinstance(value[1], int | float)
        ):
            yield float(value[0]), float(value[1])
        else:
            for item in value:
                yield from iter_coordinate_pairs(item)


def approximate_center_from_geojson(geojson_payload: dict[str, Any]) -> tuple[float, float] | None:
    coordinates: list[tuple[float, float]] = []
    for feature in geojson_payload.get("features", []):
        geometry = feature.get("geometry", {})
        coordinates.extend(iter_coordinate_pairs(geometry.get("coordinates", [])))

    if not coordinates:
        return None

    longitudes = [point[0] for point in coordinates]
    latitudes = [point[1] for point in coordinates]
    latitude = (min(latitudes) + max(latitudes)) / 2
    longitude = (min(longitudes) + max(longitudes)) / 2
    return latitude, longitude


def fetch_and_store_municipalities(session: Session) -> None:
    print_section("1. Municipios e coordenadas aproximadas")
    for capital in CAPITALS:
        ibge_code = capital["ibge_code"]
        params = {"formato": "application/vnd.geo+json"}
        url = f"{IBGE_MALHAS_URL}/municipios/{ibge_code}"

        try:
            payload = request_json(session, "ibge_malhas", url, params=params)
            coords = approximate_center_from_geojson(payload)
        except RuntimeError:
            coords = None

        if coords is None:
            coords = CAPITAL_FALLBACK_COORDS[ibge_code]
            print(f"- {capital['municipio']} ({capital['uf']}): usando coordenada fallback.")
        else:
            print(f"- {capital['municipio']} ({capital['uf']}): coordenada via malha IBGE.")

        session.merge(
            Municipality(
                ibge_code=ibge_code,
                municipio=capital["municipio"],
                uf=capital["uf"],
                latitude=coords[0],
                longitude=coords[1],
            )
        )
    session.commit()


def fetch_and_store_infodengue(
    session: Session,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
) -> None:
    print_section("2. InfoDengue - casos semanais e Rt")
    for capital in CAPITALS:
        params = {
            "geocode": capital["ibge_code"],
            "disease": DISEASE,
            "format": "json",
            "ew_start": 1,
            "ew_end": 53,
            "ey_start": start_year,
            "ey_end": end_year,
        }
        try:
            alertcity_url = os.getenv("INFO_DENGUE_ALERTCITY_URL", INFO_DENGUE_ALERTCITY_URL)
            payload = request_json(
                session,
                "infodengue_alertcity",
                alertcity_url,
                params,
            )
        except RuntimeError as exc:
            print(f"- {capital['municipio']}: falha na coleta InfoDengue ({exc}).")
            continue

        inserted = 0
        for row in payload:
            se = safe_int(row.get("SE"))
            if se is None:
                continue
            week_start = parse_infodengue_week_start(row.get("data_iniSE"))
            session.merge(
                InfoDengueWeekly(
                    ibge_code=capital["ibge_code"],
                    se=se,
                    week_start=week_start,
                    casos=to_float(row.get("casos")),
                    casos_est=to_float(row.get("casos_est")),
                    rt=to_float(row.get("Rt")),
                    p_rt1=to_float(row.get("p_rt1")),
                    inc100k=to_float(row.get("p_inc100k")),
                    nivel=safe_int(row.get("nivel")),
                    receptivo=to_float(row.get("receptivo")),
                    transmissao=to_float(row.get("transmissao")),
                    nivel_inc=to_float(row.get("nivel_inc")),
                    casprov=to_float(row.get("casprov")),
                )
            )
            inserted += 1
        print(f"- {capital['municipio']}: {inserted} semanas epidemiologicas lidas.")
    session.commit()


def get_common_latest_infodengue_week_start(session: Session) -> date:
    rows = [
        {"ibge_code": ibge_code, "week_start": week_start}
        for ibge_code, week_start in session.query(
            InfoDengueWeekly.ibge_code,
            InfoDengueWeekly.week_start,
        ).all()
    ]
    return common_latest_week_start_by_city(pd.DataFrame(rows))


def sidra_rows_to_frame(payload: list[dict[str, Any]]) -> pd.DataFrame:
    if len(payload) <= 1:
        return pd.DataFrame()
    return pd.DataFrame(payload[1:])


def fetch_sidra_table(session: Session, table: str, path: str) -> pd.DataFrame:
    url = f"{SIDRA_VALUES_URL}/{path}"
    payload = request_json(session, f"sidra_{table}", url)
    return sidra_rows_to_frame(payload)


def parse_density_table(frame: pd.DataFrame) -> dict[int, dict[str, float]]:
    indicators: dict[int, dict[str, float]] = {}
    variable_map = {
        "93": "population",
        "6318": "area_km2",
        "614": "density_per_km2",
    }
    for _, row in frame.iterrows():
        ibge_code = int(row["D1C"])
        variable = variable_map.get(str(row["D2C"]))
        if variable is None:
            continue
        indicators.setdefault(ibge_code, {})[variable] = to_float(row["V"])
    return indicators


def parse_sanitation_percentage(
    frame: pd.DataFrame,
    total_category: str,
    numerator_categories: set[str],
    category_column: str = "D4C",
) -> dict[int, float]:
    values: dict[int, dict[str, float]] = {}
    for _, row in frame.iterrows():
        ibge_code = int(row["D1C"])
        category = str(row[category_column])
        values.setdefault(ibge_code, {})
        if category == total_category:
            values[ibge_code]["total"] = to_float(row["V"])
        elif category in numerator_categories:
            values[ibge_code][category] = to_float(row["V"])

    percentages: dict[int, float] = {}
    for ibge_code, categories in values.items():
        numerator = sum(categories.get(category, 0.0) for category in numerator_categories)
        percentages[ibge_code] = calculate_percentage(numerator, categories.get("total", np.nan))
    return percentages


def parse_sidra_variables(
    frame: pd.DataFrame,
    variable_map: dict[str, str],
) -> dict[int, dict[str, float]]:
    indicators: dict[int, dict[str, float]] = {}
    if frame.empty:
        return indicators

    for _, row in frame.iterrows():
        ibge_code = int(row["D1C"])
        variable = variable_map.get(str(row["D2C"]))
        if variable is None:
            continue
        indicators.setdefault(ibge_code, {})[variable] = to_float(row["V"])
    return indicators


def parse_category_percentages(
    frame: pd.DataFrame,
    category_column: str,
    category_map: dict[str, str],
) -> dict[int, dict[str, float]]:
    indicators: dict[int, dict[str, float]] = {}
    if frame.empty:
        return indicators

    for _, row in frame.iterrows():
        category = str(row.get(category_column, ""))
        variable = category_map.get(category)
        if variable is None:
            continue
        ibge_code = int(row["D1C"])
        indicators.setdefault(ibge_code, {})[variable] = to_float(row["V"])
    return indicators


def parse_household_precarity(frame: pd.DataFrame) -> dict[int, dict[str, float]]:
    """Extrai percentuais de inadequacao sem misturar categorias SIDRA incompatíveis."""
    indicators: dict[int, dict[str, float]] = {}
    if frame.empty:
        return indicators

    selectors = {
        "pct_water_inadequate": {"D4C": "73831", "D5C": "46292", "D6C": "10972"},
        "pct_sewage_inadequate": {"D4C": "73829", "D5C": "73826", "D6C": "10972"},
        "pct_trash_inadequate": {"D4C": "73829", "D5C": "46292", "D6C": "73828"},
    }

    for _, row in frame.iterrows():
        for variable, expected_categories in selectors.items():
            is_expected_row = all(
                str(row.get(column, "")) == value
                for column, value in expected_categories.items()
            )
            if not is_expected_row:
                continue
            ibge_code = int(row["D1C"])
            indicators.setdefault(ibge_code, {})[variable] = to_float(row["V"])

    for values in indicators.values():
        components = [
            values.get("pct_water_inadequate"),
            values.get("pct_sewage_inadequate"),
            values.get("pct_trash_inadequate"),
        ]
        valid_components = [component for component in components if not pd.isna(component)]
        values["household_precarity_index"] = (
            float(np.mean(valid_components)) if valid_components else float("nan")
        )
    return indicators


def calculate_urban_indices(values: dict[str, float]) -> dict[str, float]:
    enriched = values.copy()
    population = enriched.get("population")
    urbanized_area = enriched.get("urbanized_area_km2")
    dense_area = enriched.get("dense_urban_area_km2")

    if population is not None and urbanized_area is not None and urbanized_area > 0:
        enriched["urban_density"] = population / urbanized_area
    else:
        enriched["urban_density"] = float("nan")

    enriched["dense_urban_share"] = calculate_percentage(dense_area, urbanized_area)
    return enriched


def merge_indicator_sources(*sources: dict[int, dict[str, float]]) -> dict[int, dict[str, float]]:
    merged: dict[int, dict[str, float]] = {}
    for source in sources:
        for ibge_code, values in source.items():
            merged.setdefault(ibge_code, {}).update(values)
    return merged


def fetch_and_store_ibge_indicators(session: Session) -> None:
    print_section("3. IBGE/SIDRA - demografia, saneamento e novos indexadores")
    codes = ",".join(str(capital["ibge_code"]) for capital in CAPITALS)

    density_path = f"t/4714/n6/{codes}/v/93,6318,614/p/2022?formato=json"
    sewage_path = (
        f"t/10105/n6/{codes}/v/381/p/2022/c11558/46292,46290/"
        "c2661/32776/c1/6795?formato=json"
    )
    trash_path = (
        f"t/10109/n6/{codes}/v/381/p/2022/c67/10972,72120,72121/"
        "c2661/32776/c1/6795?formato=json"
    )
    urban_path = f"t/8418/n6/{codes}/v/12747,12748,12749,12750,12751/p/all?formato=json"
    demographic_path = (
        f"t/10097/n6/{codes}/v/9175,10613,8845/p/2022/c2661/32776/c1/6795"
        "?formato=json"
    )
    schooling_path = f"t/10062/n6/{codes}/v/13285/p/2022/c58/108866/c2/6794/c86/95251?formato=json"
    entorno_path = f"t/10055/n6/{codes}/v/13306/p/2022?formato=json"
    bueiro_path = f"t/10054/n6/{codes}/v/1009599/p/2022/c11558/46292/c14/72250,72251?formato=json"
    precarity_path = (
        f"t/10099/n6/{codes}/v/1000381/p/2022/"
        "c2037/73829,73831/c11558/46292,73826/c67/10972,73828/"
        "c2661/32776/c1/6795?formato=json"
    )
    favela_path = f"t/10171/n6/{codes}/v/1013546/p/2022/c3/59998/c14/200?formato=json"

    density = parse_density_table(fetch_sidra_table(session, "4714", density_path))
    sewage_pct = parse_sanitation_percentage(
        fetch_sidra_table(session, "10105", sewage_path),
        total_category="46292",
        numerator_categories={"46290"},
    )
    trash_pct = parse_sanitation_percentage(
        fetch_sidra_table(session, "10109", trash_path),
        total_category="10972",
        numerator_categories={"72120", "72121"},
    )
    urban = parse_sidra_variables(
        fetch_sidra_table(session, "8418", urban_path),
        {
            "12747": "dense_urban_area_km2",
            "12748": "low_density_urban_area_km2",
            "12749": "urbanized_area_km2",
            "12750": "urban_lot_empty_km2",
            "12751": "mapped_area_km2",
        },
    )
    demographic = parse_sidra_variables(
        fetch_sidra_table(session, "10097", demographic_path),
        {
            "9175": "aging_index_60",
            "10613": "median_age",
            "8845": "sex_ratio",
        },
    )
    schooling = parse_sidra_variables(
        fetch_sidra_table(session, "10062", schooling_path),
        {"13285": "mean_schooling_25_plus"},
    )
    entorno = parse_sidra_variables(
        fetch_sidra_table(session, "10055", entorno_path),
        {"13306": "entorno_coverage_pct"},
    )
    bueiro = parse_category_percentages(
        fetch_sidra_table(session, "10054", bueiro_path),
        category_column="D5C",
        category_map={
            "72250": "pct_bueiro_exists",
            "72251": "pct_no_bueiro",
        },
    )
    precarity = parse_household_precarity(fetch_sidra_table(session, "10099", precarity_path))
    favela = parse_sidra_variables(
        fetch_sidra_table(session, "10171", favela_path),
        {"1013546": "pct_favela_residents"},
    )

    static_indicators = merge_indicator_sources(
        density,
        urban,
        demographic,
        schooling,
        entorno,
        bueiro,
        precarity,
        favela,
    )

    for capital in CAPITALS:
        ibge_code = capital["ibge_code"]
        values = static_indicators.get(ibge_code, {})
        values = calculate_urban_indices(values)
        session.merge(
            IBGEIndicator(
                ibge_code=ibge_code,
                population=values.get("population"),
                area_km2=values.get("area_km2"),
                density_per_km2=values.get("density_per_km2"),
                pct_esgoto_rede=sewage_pct.get(ibge_code),
                pct_lixo_coletado=trash_pct.get(ibge_code),
                dense_urban_area_km2=values.get("dense_urban_area_km2"),
                low_density_urban_area_km2=values.get("low_density_urban_area_km2"),
                urbanized_area_km2=values.get("urbanized_area_km2"),
                urban_lot_empty_km2=values.get("urban_lot_empty_km2"),
                mapped_area_km2=values.get("mapped_area_km2"),
                urban_density=values.get("urban_density"),
                dense_urban_share=values.get("dense_urban_share"),
                aging_index_60=values.get("aging_index_60"),
                median_age=values.get("median_age"),
                sex_ratio=values.get("sex_ratio"),
                mean_schooling_25_plus=values.get("mean_schooling_25_plus"),
                entorno_coverage_pct=values.get("entorno_coverage_pct"),
                pct_bueiro_exists=values.get("pct_bueiro_exists"),
                pct_no_bueiro=values.get("pct_no_bueiro"),
                pct_water_inadequate=values.get("pct_water_inadequate"),
                pct_sewage_inadequate=values.get("pct_sewage_inadequate"),
                pct_trash_inadequate=values.get("pct_trash_inadequate"),
                household_precarity_index=values.get("household_precarity_index"),
                pct_favela_residents=values.get("pct_favela_residents"),
            )
        )
        print(f"- {capital['municipio']}: indicadores SIDRA normalizados.")
    session.commit()


def fetch_and_store_weather(
    session: Session,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    end_date: date | None = None,
) -> None:
    print_section("4. Open-Meteo - historico climatico diario")
    municipalities = session.query(Municipality).order_by(Municipality.ibge_code).all()
    start_date = f"{start_year}-01-01"
    resolved_end_date = end_date or date(end_year, 12, 31)
    end_date_text = resolved_end_date.isoformat()
    daily_variables = ",".join(
        [
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "relative_humidity_2m_mean",
            "precipitation_sum",
            "precipitation_hours",
        ]
    )
    print(f"- Janela climatica solicitada: {start_date} a {end_date_text}.")

    for municipality in municipalities:
        params = {
            "latitude": municipality.latitude,
            "longitude": municipality.longitude,
            "start_date": start_date,
            "end_date": end_date_text,
            "daily": daily_variables,
            "timezone": "America/Sao_Paulo",
            "precipitation_unit": "mm",
        }
        try:
            open_meteo_url = os.getenv("OPEN_METEO_ARCHIVE_URL", OPEN_METEO_ARCHIVE_URL)
            payload = request_json(session, "open_meteo_archive", open_meteo_url, params)
        except RuntimeError as exc:
            print(f"- {municipality.municipio}: falha na coleta climatica ({exc}).")
            continue

        daily = payload.get("daily", {})
        dates = daily.get("time", [])
        for index, day in enumerate(dates):
            session.merge(
                WeatherDaily(
                    ibge_code=municipality.ibge_code,
                    weather_date=pd.to_datetime(day).date(),
                    temp_mean_c=to_float(daily["temperature_2m_mean"][index]),
                    temp_max_c=to_float(daily["temperature_2m_max"][index]),
                    temp_min_c=to_float(daily["temperature_2m_min"][index]),
                    humidity_mean_pct=to_float(daily["relative_humidity_2m_mean"][index]),
                    rain_mm=to_float(daily["precipitation_sum"][index]),
                    precipitation_hours=to_float(daily["precipitation_hours"][index]),
                )
            )
        print(f"- {municipality.municipio}: {len(dates)} dias climaticos lidos.")
    session.commit()


def read_table(engine: Engine, table_name: str) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(text(f"SELECT * FROM {table_name}"), connection)


def add_dry_streaks(weather_daily: pd.DataFrame) -> pd.DataFrame:
    frame = weather_daily.sort_values(["ibge_code", "weather_date"]).copy()
    frame["is_dry_day"] = frame["rain_mm"].fillna(0) < 1.0
    streaks: list[int] = []
    current_code = None
    current_streak = 0

    for row in frame.itertuples(index=False):
        if row.ibge_code != current_code:
            current_code = row.ibge_code
            current_streak = 0
        if row.is_dry_day:
            current_streak += 1
        else:
            current_streak = 0
        streaks.append(current_streak)

    frame["dry_streak"] = streaks
    return frame


def aggregate_weather_weekly(weather_daily: pd.DataFrame) -> pd.DataFrame:
    weather = weather_daily.copy()
    weather["weather_date"] = pd.to_datetime(weather["weather_date"])
    weather = add_dry_streaks(weather)
    weather["week_start"] = weather["weather_date"].apply(week_start_sunday)

    weekly = (
        weather.groupby(["ibge_code", "week_start"], as_index=False)
        .agg(
            temp_mean_c=("temp_mean_c", "mean"),
            temp_max_c=("temp_max_c", "max"),
            temp_min_c=("temp_min_c", "min"),
            humidity_mean_pct=("humidity_mean_pct", "mean"),
            rain_mm=("rain_mm", "sum"),
            precipitation_hours=("precipitation_hours", "sum"),
            dry_days_week=("is_dry_day", "sum"),
            max_dry_streak_week=("dry_streak", "max"),
        )
        .sort_values(["ibge_code", "week_start"])
    )
    return weekly


def add_lag_features(frame: pd.DataFrame) -> pd.DataFrame:
    dataset = frame.sort_values(["ibge_code", "week_start"]).copy()
    dataset["week_start"] = pd.to_datetime(dataset["week_start"])

    if "se" in dataset.columns:
        dataset["epi_week"] = dataset["se"].apply(
            lambda value: int(value) % 100 if not pd.isna(value) else np.nan
        )
    else:
        dataset["epi_week"] = dataset["week_start"].dt.isocalendar().week.astype(float)

    dataset["season_sin"] = np.sin(2 * np.pi * dataset["epi_week"] / 53)
    dataset["season_cos"] = np.cos(2 * np.pi * dataset["epi_week"] / 53)

    climate_lag_columns = [
        "rain_mm",
        "temp_mean_c",
        "humidity_mean_pct",
        "dry_days_week",
        "max_dry_streak_week",
        "precipitation_hours",
    ]
    climate_lag_columns = [column for column in climate_lag_columns if column in dataset.columns]

    for lag in range(1, 5):
        for column in climate_lag_columns:
            dataset[f"{column}_lag_{lag}"] = dataset.groupby("ibge_code")[column].shift(lag)

    for window in [2, 4, 8]:
        dataset[f"rain_sum_{window}w"] = dataset.groupby("ibge_code")["rain_mm"].transform(
            lambda series, window=window: series.rolling(window=window, min_periods=1).sum()
        )

    if {"ibge_code", "epi_week", "rain_mm"}.issubset(dataset.columns):
        dataset["rain_weekly_climatology"] = dataset.groupby(["ibge_code", "epi_week"])[
            "rain_mm"
        ].transform("mean")
        dataset["rain_anomaly_city_week"] = (
            dataset["rain_mm"] - dataset["rain_weekly_climatology"]
        )
    if {"ibge_code", "epi_week", "temp_mean_c"}.issubset(dataset.columns):
        dataset["temp_weekly_climatology"] = dataset.groupby(["ibge_code", "epi_week"])[
            "temp_mean_c"
        ].transform("mean")
        dataset["temp_anomaly_city_week"] = (
            dataset["temp_mean_c"] - dataset["temp_weekly_climatology"]
        )

    epidemiological_columns = [
        "casos",
        "Rt",
        "inc100k",
        "p_rt1",
        "nivel",
        "receptivo",
        "transmissao",
        "nivel_inc",
        "casprov",
    ]
    for column in [column for column in epidemiological_columns if column in dataset.columns]:
        lagged_name = "Rt_lag_1" if column == "Rt" else f"{column}_lag_1"
        dataset[lagged_name] = dataset.groupby("ibge_code")[column].shift(1)

    if {"temp_mean_c_lag_1", "rain_sum_2w"}.issubset(dataset.columns):
        dataset["hot_wet_index"] = dataset["temp_mean_c_lag_1"] * dataset["rain_sum_2w"]
    if {"max_dry_streak_week_lag_1", "rain_mm"}.issubset(dataset.columns):
        dataset["dry_then_rain_index"] = dataset["max_dry_streak_week_lag_1"] * dataset["rain_mm"]

    dataset["casos_next_week"] = dataset.groupby("ibge_code")["casos"].shift(-1)
    dataset["cases_growth"] = dataset["casos"] - dataset["casos_lag_1"]
    dataset["cases_growth_next_week"] = dataset["casos_next_week"] - dataset["casos"]
    return dataset


def build_final_dataset(
    engine: Engine,
    export_path: Path | None = FINAL_DATASET_PATH,
    analysis_cutoff_week_start: date | None = None,
) -> pd.DataFrame:
    print_section("5. Consolidacao da base final")
    municipalities = read_table(engine, "municipios")
    infodengue = read_table(engine, "infodengue_weekly").rename(columns={"rt": "Rt"})
    indicators = read_table(engine, "ibge_indicators")
    weather_daily = read_table(engine, "weather_daily")

    infodengue["week_start"] = pd.to_datetime(infodengue["week_start"]).dt.date
    if analysis_cutoff_week_start is not None:
        infodengue = infodengue[infodengue["week_start"] <= analysis_cutoff_week_start]
    weather_weekly = aggregate_weather_weekly(weather_daily)

    dataset = (
        infodengue.merge(weather_weekly, on=["ibge_code", "week_start"], how="left")
        .merge(indicators, on="ibge_code", how="left")
        .merge(municipalities, on="ibge_code", how="left")
    )
    dataset = add_lag_features(dataset)
    dataset = dataset.sort_values(["week_start", "ibge_code"]).reset_index(drop=True)
    period_label = dataset_period_label(dataset)

    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(export_path, index=False, encoding="utf-8")
        print(f"Base final exportada: {export_path}")
    print(f"Linhas: {dataset.shape[0]} | Colunas: {dataset.shape[1]}")
    print(f"Recorte consolidado: {period_label}")
    return dataset


def show_required_eda(dataset: pd.DataFrame) -> None:
    print_section("6. Analise Exploratoria dos Dados (EDA)")
    print("\nCinco primeiras linhas:")
    print(dataset.head())
    print("\nCinco ultimas linhas:")
    print(dataset.tail())
    print(
        "\nQuantidade de linhas e colunas: "
        f"{dataset.shape[0]} linhas x {dataset.shape[1]} colunas"
    )
    print("\nTipos de dados e memoria:")
    buffer = io.StringIO()
    dataset.info(buf=buffer)
    print(buffer.getvalue())
    print("\nContagem de valores nulos por coluna:")
    print(dataset.isna().sum().sort_values(ascending=False))
    print("\nEstatisticas descritivas:")
    print(dataset.describe(include="all"))


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": CHART_TOKENS["surface"],
            "axes.facecolor": CHART_TOKENS["panel"],
            "axes.edgecolor": CHART_TOKENS["axis"],
            "axes.labelcolor": CHART_TOKENS["ink"],
            "axes.titlecolor": CHART_TOKENS["ink"],
            "xtick.color": CHART_TOKENS["ink"],
            "ytick.color": CHART_TOKENS["ink"],
            "grid.color": CHART_TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        },
    )


def add_chart_header(
    fig: plt.Figure,
    ax: plt.Axes,
    title: str,
    subtitle: str,
    *,
    top: float = 0.82,
) -> None:
    ax.set_title("")
    fig.tight_layout(rect=(0, 0, 1, top))
    left = ax.get_position().x0
    fig.text(
        left,
        0.965,
        title,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="semibold",
        color=CHART_TOKENS["ink"],
    )
    fig.text(
        left,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=10,
        color=CHART_TOKENS["muted"],
    )
    sns.despine(ax=ax)


def save_chart(fig: plt.Figure, ax: plt.Axes, path: Path, title: str, subtitle: str) -> None:
    add_chart_header(fig, ax, title, subtitle)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def case_label(value: float) -> str:
    if pd.isna(value):
        return ""
    abs_value = abs(value)
    if abs_value >= 1_000_000:
        return f"{value / 1_000_000:.1f} mi".replace(".", ",")
    if abs_value >= 10_000:
        return f"{value / 1_000:.0f} mil"
    if abs_value >= 1_000:
        return f"{value / 1_000:.1f} mil".replace(".", ",")
    return f"{value:.0f}"


def apply_case_formatter(axis: mticker.Axis) -> None:
    axis.set_major_formatter(mticker.FuncFormatter(lambda value, _: case_label(value)))


def set_log1p_case_axis(ax: plt.Axes, axis_name: str, max_value: float) -> None:
    useful_ticks = [0, 10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]
    ticks = [tick for tick in useful_ticks if tick <= max_value * 1.05]
    if not ticks:
        ticks.append(float(max_value))
    elif max_value > ticks[-1] * 1.8:
        ticks.append(float(max_value))
    positions = np.log1p(ticks)
    labels = [case_label(tick) for tick in ticks]
    if axis_name == "x":
        ax.set_xticks(positions, labels)
    else:
        ax.set_yticks(positions, labels)


def with_region(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["regiao"] = result["uf"].map(REGION_BY_UF).fillna("Sem região")
    return result


def label_selected_points(
    ax: plt.Axes,
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    label_col: str,
    *,
    max_labels: int = 7,
) -> None:
    if frame.empty:
        return
    selected_indexes: set[int] = set()
    for column in [x_col, y_col]:
        selected_indexes.update(frame.nlargest(max(2, max_labels // 2), column).index.tolist())
    selected = frame.loc[list(selected_indexes)].head(max_labels)
    for _, row in selected.iterrows():
        ax.annotate(
            str(row[label_col]),
            xy=(row[x_col], row[y_col]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color=CHART_TOKENS["ink"],
        )


def region_legend(ax: plt.Axes, title: str = "Região") -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend(
        handles,
        labels,
        title=title,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        ncol=min(len(labels), 5),
        borderaxespad=0,
    )


def save_required_figures(dataset: pd.DataFrame) -> None:
    print_section("7. Gráficos obrigatórios")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    use_chart_theme()
    period_label = dataset_period_label(dataset)

    cases_by_city = (
        dataset.groupby("municipio", as_index=False)["casos"]
        .sum()
        .sort_values("casos", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.barplot(
        data=cases_by_city,
        x="casos",
        y="municipio",
        color=COLOR_FAMILIES["pink"]["base"],
        edgecolor=COLOR_FAMILIES["pink"]["dark"],
        linewidth=0.8,
        ax=ax,
    )
    max_cases = cases_by_city["casos"].max()
    ax.set_xlim(0, max_cases * 1.14)
    for patch in ax.patches:
        value = patch.get_width()
        ax.text(
            value + max_cases * 0.012,
            patch.get_y() + patch.get_height() / 2,
            case_label(value),
            va="center",
            fontsize=8,
            color=CHART_TOKENS["ink"],
        )
    apply_case_formatter(ax.xaxis)
    ax.set_xlabel("Casos notificados acumulados")
    ax.set_ylabel("Capital")
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "bar_cases_by_city.png",
        "Casos acumulados de dengue por capital",
        f"Soma dos casos semanais notificados pela InfoDengue nas 27 capitais, {period_label}.",
    )

    cases = dataset["casos"].dropna()
    hist_frame = pd.DataFrame({"casos_log": np.log1p(cases)})
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.histplot(
        data=hist_frame,
        x="casos_log",
        bins=42,
        kde=True,
        color=COLOR_FAMILIES["blue"]["base"],
        edgecolor=COLOR_FAMILIES["blue"]["dark"],
        linewidth=0.6,
        ax=ax,
    )
    median_cases = float(cases.median())
    ax.axvline(
        np.log1p(median_cases),
        color=CHART_TOKENS["ink"],
        linestyle=":",
        linewidth=1.2,
        label=f"Mediana: {case_label(median_cases)} casos",
    )
    set_log1p_case_axis(ax, "x", float(cases.max()))
    ax.set_xlabel("Casos semanais notificados")
    ax.set_ylabel("Frequência de semanas-capital")
    ax.legend(loc="upper right", frameon=False)
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "hist_cases.png",
        "Distribuição dos casos semanais de dengue",
        f"Semanas-capital no período {period_label}; eixo X em escala logarítmica.",
    )

    rain = dataset[["rain_mm_lag_2", "casos"]].dropna().copy()
    rain["casos_log"] = np.log1p(rain["casos"])
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.scatterplot(
        data=rain,
        x="rain_mm_lag_2",
        y="casos_log",
        color=COLOR_FAMILIES["blue"]["mid"],
        edgecolor=COLOR_FAMILIES["blue"]["dark"],
        linewidth=0.2,
        alpha=0.32,
        ax=ax,
    )
    set_log1p_case_axis(ax, "y", float(rain["casos"].max()))
    ax.set_xlabel("Chuva acumulada duas semanas antes (mm)")
    ax.set_ylabel("Casos semanais notificados")
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "scatter_rain_lag_cases.png",
        "Chuva com atraso de duas semanas e casos de dengue",
        f"Cada ponto representa uma capital em uma semana de {period_label}; eixo Y em log1p.",
    )

    alert = dataset[["nivel", "casos"]].dropna().copy()
    alert["casos_log"] = np.log1p(alert["casos"])
    alert["nivel_label"] = alert["nivel"].map(lambda value: f"Nível {int(value)}")
    level_order = [f"Nível {level}" for level in sorted(alert["nivel"].unique())]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.boxplot(
        data=alert,
        x="nivel_label",
        y="casos_log",
        order=level_order,
        color=COLOR_FAMILIES["pink"]["base"],
        linewidth=1.0,
        fliersize=2.2,
        ax=ax,
    )
    set_log1p_case_axis(ax, "y", float(alert["casos"].max()))
    ax.set_xlabel("Nível de alerta InfoDengue")
    ax.set_ylabel("Casos semanais notificados")
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "box_cases_by_alert.png",
        "Casos semanais por nível de alerta InfoDengue",
        f"Níveis de alerta observados em {period_label}; eixo Y em log1p.",
    )

    corr_columns = [
        "casos",
        "casos_next_week",
        "density_per_km2",
        "urban_density",
        "dense_urban_share",
        "pct_esgoto_rede",
        "pct_lixo_coletado",
        "household_precarity_index",
        "pct_favela_residents",
        "rain_mm",
        "rain_sum_2w",
        "rain_sum_4w",
        "hot_wet_index",
        "dry_then_rain_index",
        "rain_mm_lag_1",
        "rain_mm_lag_2",
        "rain_mm_lag_3",
        "rain_mm_lag_4",
        "temp_mean_c",
        "humidity_mean_pct",
        "casos_lag_1",
        "Rt_lag_1",
        "inc100k_lag_1",
    ]
    available_columns = [column for column in corr_columns if column in dataset.columns]
    corr_label_map = {
        "casos": "Casos atuais",
        "casos_next_week": "Casos próx. semana",
        "density_per_km2": "Densidade demográfica",
        "urban_density": "Densidade urbanizada",
        "dense_urban_share": "Área urbana densa",
        "pct_esgoto_rede": "Esgoto em rede",
        "pct_lixo_coletado": "Lixo coletado",
        "household_precarity_index": "Precariedade domiciliar",
        "pct_favela_residents": "Moradores em favelas",
        "rain_mm": "Chuva na semana",
        "rain_sum_2w": "Chuva 2 semanas",
        "rain_sum_4w": "Chuva 4 semanas",
        "hot_wet_index": "Índice calor-chuva",
        "dry_then_rain_index": "Seca seguida de chuva",
        "rain_mm_lag_1": "Chuva lag 1",
        "rain_mm_lag_2": "Chuva lag 2",
        "rain_mm_lag_3": "Chuva lag 3",
        "rain_mm_lag_4": "Chuva lag 4",
        "temp_mean_c": "Temperatura média",
        "humidity_mean_pct": "Umidade média",
        "casos_lag_1": "Casos semana anterior",
        "Rt_lag_1": "Rt semana anterior",
        "inc100k_lag_1": "Incidência anterior",
    }
    corr_frame = dataset[available_columns].rename(columns=corr_label_map)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr_frame.corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        square=True,
        linewidths=0.35,
        linecolor=CHART_TOKENS["panel"],
        annot_kws={"size": 7},
        cbar_kws={"label": "Correlação de Pearson"},
        ax=ax,
    )
    ax.tick_params(axis="x", labelrotation=45)
    ax.tick_params(axis="y", labelrotation=0)
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "correlation_matrix.png",
        "Matriz de correlação das variáveis analíticas",
        f"Correlação de Pearson entre casos, clima, estrutura urbana e memória, {period_label}.",
    )

    if {"hot_wet_index", "casos_next_week"}.issubset(dataset.columns):
        hot_wet = dataset[["hot_wet_index", "casos_next_week", "uf"]].dropna()
        if not hot_wet.empty:
            hot_wet = with_region(hot_wet)
            hot_wet["casos_log"] = np.log1p(hot_wet["casos_next_week"])
            fig, ax = plt.subplots(figsize=(11, 7))
            sns.scatterplot(
                data=hot_wet,
                x="hot_wet_index",
                y="casos_log",
                hue="regiao",
                hue_order=list(REGION_PALETTE),
                palette=REGION_PALETTE,
                edgecolor=CHART_TOKENS["panel"],
                linewidth=0.2,
                alpha=0.45,
                ax=ax,
            )
            set_log1p_case_axis(ax, "y", float(hot_wet["casos_next_week"].max()))
            ax.set_xlabel("Índice calor-chuva")
            ax.set_ylabel("Casos na próxima semana")
            region_legend(ax)
            save_chart(
                fig,
                ax,
                FIGURES_DIR / "hot_wet_index_vs_cases.png",
                "Índice calor-chuva e casos da semana seguinte",
                f"O índice combina temperatura defasada e chuva acumulada; período {period_label}.",
            )

    if {"casos_lag_1", "casos_next_week"}.issubset(dataset.columns):
        memory = dataset[["casos_lag_1", "casos_next_week", "uf"]].dropna()
        if not memory.empty:
            memory = with_region(memory)
            memory["casos_lag_log"] = np.log1p(memory["casos_lag_1"])
            memory["casos_next_log"] = np.log1p(memory["casos_next_week"])
            fig, ax = plt.subplots(figsize=(11, 7))
            sns.scatterplot(
                data=memory,
                x="casos_lag_log",
                y="casos_next_log",
                hue="regiao",
                hue_order=list(REGION_PALETTE),
                palette=REGION_PALETTE,
                edgecolor=CHART_TOKENS["panel"],
                linewidth=0.2,
                alpha=0.45,
                ax=ax,
            )
            max_memory = float(max(memory["casos_lag_1"].max(), memory["casos_next_week"].max()))
            ax.plot(
                [0, np.log1p(max_memory)],
                [0, np.log1p(max_memory)],
                color=CHART_TOKENS["ink"],
                linestyle=":",
                linewidth=1.2,
            )
            set_log1p_case_axis(ax, "x", max_memory)
            set_log1p_case_axis(ax, "y", max_memory)
            ax.set_xlabel("Casos da semana anterior")
            ax.set_ylabel("Casos na próxima semana")
            region_legend(ax)
            save_chart(
                fig,
                ax,
                FIGURES_DIR / "memory_vs_next_cases.png",
                "Memória epidemiológica e casos da semana seguinte",
                "A linha pontilhada indica manutenção do volume de casos; "
                "ambos os eixos usam log1p.",
            )

    if {"urban_density", "casos_next_week"}.issubset(dataset.columns):
        urban = (
            dataset.groupby(["municipio", "uf"], as_index=False)
            .agg(
                urban_density=("urban_density", "first"),
                casos_next_week=("casos_next_week", "mean"),
            )
            .dropna()
        )
        if not urban.empty:
            urban = with_region(urban)
            fig, ax = plt.subplots(figsize=(11, 7))
            sns.scatterplot(
                data=urban,
                x="urban_density",
                y="casos_next_week",
                hue="regiao",
                hue_order=list(REGION_PALETTE),
                palette=REGION_PALETTE,
                s=95,
                edgecolor=CHART_TOKENS["ink"],
                linewidth=0.45,
                ax=ax,
            )
            label_selected_points(ax, urban, "urban_density", "casos_next_week", "municipio")
            apply_case_formatter(ax.yaxis)
            ax.set_xlabel("Habitantes por km² urbanizado")
            ax.set_ylabel("Média de casos na próxima semana")
            region_legend(ax)
            save_chart(
                fig,
                ax,
                FIGURES_DIR / "urban_pressure_vs_cases.png",
                "Pressão urbana e casos futuros médios",
                "Cada ponto representa uma capital; casos futuros são a média semanal "
                f"de {period_label}.",
            )

    if {"household_precarity_index", "Rt"}.issubset(dataset.columns):
        rt_summary = (
            dataset.assign(rt_above_one=dataset["Rt"] > 1)
            .groupby(["municipio", "uf"], as_index=False)
            .agg(
                household_precarity_index=("household_precarity_index", "first"),
                rt_above_one_share=("rt_above_one", "mean"),
            )
            .dropna()
        )
        if not rt_summary.empty:
            rt_summary = with_region(rt_summary)
            fig, ax = plt.subplots(figsize=(11, 7))
            sns.scatterplot(
                data=rt_summary,
                x="household_precarity_index",
                y="rt_above_one_share",
                hue="regiao",
                hue_order=list(REGION_PALETTE),
                palette=REGION_PALETTE,
                s=90,
                edgecolor=CHART_TOKENS["ink"],
                linewidth=0.45,
                ax=ax,
            )
            label_selected_points(
                ax,
                rt_summary,
                "household_precarity_index",
                "rt_above_one_share",
                "municipio",
            )
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.set_xlabel("Índice médio de precariedade domiciliar (%)")
            ax.set_ylabel("Semanas com Rt > 1")
            region_legend(ax)
            save_chart(
                fig,
                ax,
                FIGURES_DIR / "precarity_vs_rt.png",
                "Precariedade domiciliar e sustentação da transmissão",
                "Cada ponto é uma capital; eixo Y mostra semanas com Rt acima de 1 "
                f"em {period_label}.",
            )

    if {"mean_schooling_25_plus", "casos_next_week"}.issubset(dataset.columns):
        vulnerability = (
            dataset.groupby(["municipio", "uf"], as_index=False)
            .agg(
                mean_schooling_25_plus=("mean_schooling_25_plus", "first"),
                casos_next_week=("casos_next_week", "mean"),
            )
            .dropna()
        )
        if not vulnerability.empty:
            vulnerability = with_region(vulnerability)
            vulnerability["casos_log"] = np.log1p(vulnerability["casos_next_week"])
            fig, ax = plt.subplots(figsize=(11, 7))
            sns.scatterplot(
                data=vulnerability,
                x="mean_schooling_25_plus",
                y="casos_log",
                hue="regiao",
                hue_order=list(REGION_PALETTE),
                palette=REGION_PALETTE,
                s=95,
                edgecolor=CHART_TOKENS["ink"],
                linewidth=0.45,
                ax=ax,
            )
            label_selected_points(
                ax,
                vulnerability,
                "mean_schooling_25_plus",
                "casos_log",
                "municipio",
            )
            set_log1p_case_axis(ax, "y", float(vulnerability["casos_next_week"].max()))
            ax.set_xlabel("Anos médios de estudo - população com 25 anos ou mais")
            ax.set_ylabel("Média de casos na próxima semana")
            region_legend(ax)
            save_chart(
                fig,
                ax,
                FIGURES_DIR / "vulnerability_vs_cases.png",
                "Educação adulta e média de casos futuros",
                f"Cada ponto é uma capital em {period_label}; eixo Y em log1p.",
            )

    print(f"Figuras salvas em: {FIGURES_DIR}")


def explain_analytical_reasoning(dataset: pd.DataFrame) -> None:
    print_section("8. Raciocinio analitico: procurando o furo no balde")

    lag_correlations: dict[str, float] = {}
    for lag in range(1, 5):
        column = f"rain_mm_lag_{lag}"
        valid = dataset[[column, "casos_next_week"]].dropna()
        if len(valid) > 1:
            lag_correlations[column] = valid[column].corr(valid["casos_next_week"])

    if lag_correlations:
        best_lag = max(lag_correlations, key=lambda item: abs(lag_correlations[item]))
        best_value = lag_correlations[best_lag]
        print(
            "Lag chuva-casos futuros: a maior correlacao observada foi em "
            f"{best_lag} contra `casos_next_week` (correlacao={best_value:.3f})."
        )
        print(
            "Leitura academica: isso sugere que o efeito da chuva nao precisa aparecer "
            "na mesma semana; ele pode emergir apos a janela biologica do vetor."
        )

    sanitation = dataset[["municipio", "pct_esgoto_rede", "Rt"]].dropna().copy()
    if not sanitation.empty:
        sanitation["grupo_saneamento"] = np.where(
            sanitation["pct_esgoto_rede"] < sanitation["pct_esgoto_rede"].median(),
            "menor cobertura",
            "maior cobertura",
        )
        rt_summary = (
            sanitation.assign(rt_maior_1=sanitation["Rt"] > 1)
            .groupby("grupo_saneamento")["rt_maior_1"]
            .mean()
            .sort_index()
        )
        print("\nSaneamento e sustentacao da transmissao:")
        for group, value in rt_summary.items():
            print(f"- {group}: {value:.1%} das semanas com Rt > 1.")
        print(
            "Leitura academica: quando a infraestrutura e fragil, a cidade tende a "
            "ter mais dificuldade de interromper a transmissao mesmo depois do pico climatico."
        )

    precarity_columns = ["household_precarity_index", "Rt"]
    if set(precarity_columns).issubset(dataset.columns):
        precarity = dataset[precarity_columns].dropna().copy()
        if not precarity.empty:
            precarity["grupo_precariedade"] = np.where(
                precarity["household_precarity_index"]
                < precarity["household_precarity_index"].median(),
                "menor precariedade",
                "maior precariedade",
            )
            precarity_summary = (
                precarity.assign(rt_maior_1=precarity["Rt"] > 1)
                .groupby("grupo_precariedade")["rt_maior_1"]
                .mean()
                .sort_index()
            )
            print("\nPrecariedade domiciliar e sustentacao da epidemia:")
            for group, value in precarity_summary.items():
                print(f"- {group}: {value:.1%} das semanas com Rt > 1.")

    density = dataset[["urban_density", "cases_growth_next_week", "Rt_lag_1"]].dropna().copy()
    density = density[density["Rt_lag_1"] > 1]
    if not density.empty:
        density["grupo_densidade"] = np.where(
            density["urban_density"] < density["urban_density"].median(),
            "menor pressao urbana",
            "maior pressao urbana",
        )
        growth_summary = (
            density.groupby("grupo_densidade")["cases_growth_next_week"].mean().sort_index()
        )
        print("\nAdensamento urbano e velocidade inicial:")
        for group, value in growth_summary.items():
            print(f"- {group}: crescimento medio semanal de {value:.2f} casos.")
        print(
            "Leitura academica: em areas densas, a proximidade entre hospedeiros pode "
            "acelerar a inclinacao inicial da curva de contagio."
        )

    vulnerability_columns = ["mean_schooling_25_plus", "pct_favela_residents", "casos_next_week"]
    available_vulnerability = [
        column for column in vulnerability_columns if column in dataset.columns
    ]
    if "casos_next_week" in available_vulnerability and len(available_vulnerability) > 1:
        vulnerability = dataset[available_vulnerability].dropna()
        if not vulnerability.empty:
            print("\nVulnerabilidade social e exposicao ao risco:")
            for column in available_vulnerability:
                if column == "casos_next_week":
                    continue
                correlation = vulnerability[column].corr(vulnerability["casos_next_week"])
                print(f"- {column}: correlacao com casos futuros = {correlation:.3f}.")
            print(
                "Leitura academica: esses indicadores nao substituem a vigilancia "
                "epidemiologica, mas ajudam a mostrar onde a epidemia encontra terreno "
                "socialmente mais vulneravel."
            )


def build_model_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=500,
                    random_state=42,
                    min_samples_leaf=2,
                    max_features="log2",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def get_feature_names(model: Pipeline) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def clean_model_feature_name(feature_name: str) -> str:
    if "__" in feature_name:
        return feature_name.split("__", 1)[1]
    return feature_name


def baseline_numeric_features() -> list[str]:
    return [
        "population",
        "area_km2",
        "density_per_km2",
        "pct_esgoto_rede",
        "pct_lixo_coletado",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "humidity_mean_pct",
        "rain_mm",
        "precipitation_hours",
        "dry_days_week",
        "max_dry_streak_week",
        "rain_mm_lag_1",
        "rain_mm_lag_2",
        "rain_mm_lag_3",
        "rain_mm_lag_4",
        "temp_mean_c_lag_1",
        "temp_mean_c_lag_2",
        "temp_mean_c_lag_3",
        "temp_mean_c_lag_4",
        "humidity_mean_pct_lag_1",
        "humidity_mean_pct_lag_2",
        "humidity_mean_pct_lag_3",
        "humidity_mean_pct_lag_4",
        "dry_days_week_lag_1",
        "dry_days_week_lag_2",
        "dry_days_week_lag_3",
        "dry_days_week_lag_4",
        "casos_lag_1",
        "Rt_lag_1",
        "inc100k_lag_1",
    ]


def all_extra_numeric_features() -> list[str]:
    return [
        "dense_urban_area_km2",
        "low_density_urban_area_km2",
        "urbanized_area_km2",
        "urban_lot_empty_km2",
        "mapped_area_km2",
        "urban_density",
        "dense_urban_share",
        "aging_index_60",
        "median_age",
        "sex_ratio",
        "mean_schooling_25_plus",
        "entorno_coverage_pct",
        "pct_bueiro_exists",
        "pct_no_bueiro",
        "pct_water_inadequate",
        "pct_sewage_inadequate",
        "pct_trash_inadequate",
        "household_precarity_index",
        "pct_favela_residents",
        "max_dry_streak_week_lag_1",
        "max_dry_streak_week_lag_2",
        "max_dry_streak_week_lag_3",
        "max_dry_streak_week_lag_4",
        "precipitation_hours_lag_1",
        "precipitation_hours_lag_2",
        "precipitation_hours_lag_3",
        "precipitation_hours_lag_4",
        "rain_sum_2w",
        "rain_sum_4w",
        "rain_sum_8w",
        "rain_weekly_climatology",
        "rain_anomaly_city_week",
        "temp_weekly_climatology",
        "temp_anomaly_city_week",
        "hot_wet_index",
        "dry_then_rain_index",
        "season_sin",
        "season_cos",
        "p_rt1_lag_1",
        "nivel_lag_1",
        "receptivo_lag_1",
        "transmissao_lag_1",
        "nivel_inc_lag_1",
        "casprov_lag_1",
    ]


def operational_extra_numeric_features() -> list[str]:
    return [
        "rain_sum_2w",
        "rain_sum_4w",
        "rain_sum_8w",
        "rain_anomaly_city_week",
        "temp_anomaly_city_week",
        "hot_wet_index",
        "dry_then_rain_index",
        "season_sin",
        "season_cos",
        "aging_index_60",
        "median_age",
        "sex_ratio",
        "mean_schooling_25_plus",
    ]


def memory_feature_names() -> set[str]:
    return {
        "casos_lag_1",
        "Rt_lag_1",
        "inc100k_lag_1",
        "p_rt1_lag_1",
        "nivel_lag_1",
        "receptivo_lag_1",
        "transmissao_lag_1",
        "nivel_inc_lag_1",
        "casprov_lag_1",
    }


def leakage_feature_names() -> set[str]:
    return {
        "casos",
        "casos_est",
        "casos_next_week",
        "cases_growth",
        "cases_growth_next_week",
        "Rt",
        "inc100k",
        "p_rt1",
        "nivel",
        "receptivo",
        "transmissao",
        "nivel_inc",
        "casprov",
    }


def enriched_numeric_features() -> list[str]:
    return baseline_numeric_features() + operational_extra_numeric_features()


def all_enriched_numeric_features() -> list[str]:
    return baseline_numeric_features() + all_extra_numeric_features()


def explanatory_numeric_features() -> list[str]:
    return [
        feature
        for feature in all_enriched_numeric_features()
        if feature not in memory_feature_names()
    ]


def remove_leakage_features(features: list[str]) -> list[str]:
    return [feature for feature in features if feature not in leakage_feature_names()]


def feature_family(feature_name: str) -> str:
    name = clean_model_feature_name(feature_name)
    climate_tokens = [
        "rain",
        "temp",
        "humidity",
        "dry",
        "precipitation",
        "season",
        "hot_wet",
    ]
    sanitation_tokens = [
        "esgoto",
        "lixo",
        "water",
        "sewage",
        "trash",
        "precarity",
        "bueiro",
        "entorno",
    ]
    urban_tokens = ["urban", "density", "area", "favela", "population"]
    vulnerability_tokens = ["aging", "median_age", "sex_ratio", "schooling", "uf_"]
    memory_tokens = ["casos_lag", "Rt_lag", "inc100k_lag", "p_rt1", "nivel", "casprov"]
    memory_tokens.extend(["receptivo", "transmissao"])

    if any(token in name for token in memory_tokens):
        return "memoria_epidemiologica"
    if any(token in name for token in climate_tokens):
        return "clima"
    if any(token in name for token in sanitation_tokens):
        return "saneamento_e_entorno"
    if any(token in name for token in urban_tokens):
        return "pressao_urbana"
    if any(token in name for token in vulnerability_tokens):
        return "vulnerabilidade_social"
    return "outros"


def split_train_test_by_time(
    model_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    weeks = sorted(model_data["week_start"].dropna().unique())
    split_index = max(1, int(len(weeks) * 0.8))
    split_week = weeks[split_index - 1]
    train_data = model_data[model_data["week_start"] <= split_week]
    test_data = model_data[model_data["week_start"] > split_week]

    if train_data.empty or test_data.empty:
        raise RuntimeError("Nao ha dados suficientes para separar treino e teste por tempo.")
    return train_data, test_data, pd.Timestamp(split_week)


def train_model_scenario(
    name: str,
    dataset: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Any]:
    target = "casos_next_week"
    model_data = dataset.dropna(subset=[target, "week_start"]).copy()
    model_data["week_start"] = pd.to_datetime(model_data["week_start"])
    model_data = model_data.sort_values(["week_start", "ibge_code"]).reset_index(drop=True)

    numeric_features = remove_leakage_features(numeric_features)
    available_numeric = [column for column in numeric_features if column in model_data.columns]
    available_categorical = [
        column for column in categorical_features if column in model_data.columns
    ]
    available_features = available_numeric + available_categorical

    train_data, test_data, split_week = split_train_test_by_time(model_data)
    x_train = train_data[available_features]
    y_train = train_data[target]
    x_test = test_data[available_features]
    y_test = test_data[target]

    model = build_model_pipeline(available_numeric, available_categorical)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    mse = mean_squared_error(y_test, predictions)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    feature_names = get_feature_names(model)
    importances = model.named_steps["model"].feature_importances_
    importance_frame = pd.DataFrame(
        {
            "feature": [clean_model_feature_name(feature) for feature in feature_names],
            "raw_feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)
    importance_frame["family"] = importance_frame["feature"].apply(feature_family)

    predictions_frame = test_data[
        ["municipio", "uf", "week_start", "casos", "casos_next_week"]
    ].copy()
    predictions_frame["previsto"] = predictions
    predictions_frame["erro_abs"] = (
        predictions_frame["casos_next_week"] - predictions_frame["previsto"]
    ).abs()

    return {
        "name": name,
        "model": model,
        "metrics": {
            "cenario": name,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "n_features": len(available_features),
            "n_train": len(train_data),
            "n_test": len(test_data),
            "split_week": split_week.date(),
        },
        "importance_frame": importance_frame,
        "predictions_frame": predictions_frame,
        "x_test": x_test,
        "test_data": test_data,
        "available_features": available_features,
        "numeric_features": available_numeric,
        "categorical_features": available_categorical,
    }


def summarize_family_importance(result: dict[str, Any]) -> pd.DataFrame:
    importance_frame = result["importance_frame"].copy()
    family_importance = (
        importance_frame.groupby("family", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    family_importance["cenario"] = result["name"]
    return family_importance


def save_model_comparison_figures(
    comparison: pd.DataFrame,
    family_importance: pd.DataFrame,
) -> None:
    use_chart_theme()
    metrics_to_plot = comparison.melt(
        id_vars="cenario",
        value_vars=["rmse", "mae"],
        var_name="metrica",
        value_name="valor",
    )
    metrics_to_plot["cenario_label"] = metrics_to_plot["cenario"].map(SCENARIO_LABELS)
    metrics_to_plot["cenario_plot"] = metrics_to_plot["cenario"].map(
        {
            "Baseline atual": "Baseline\natual",
            "Operacional enriquecido": "Operacional\nenriquecido",
            "Explicativo sem memoria forte": "Explicativo\nsem memória",
        }
    )
    metrics_to_plot["metrica_label"] = metrics_to_plot["metrica"].map(
        {"rmse": "RMSE", "mae": "MAE"}
    )
    scenario_order = [
        "Baseline\natual",
        "Operacional\nenriquecido",
        "Explicativo\nsem memória",
    ]
    metric_palette = {
        "RMSE": COLOR_FAMILIES["blue"]["mid"],
        "MAE": COLOR_FAMILIES["orange"]["base"],
    }

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(
        data=metrics_to_plot,
        x="cenario_plot",
        y="valor",
        hue="metrica_label",
        order=scenario_order,
        palette=metric_palette,
        edgecolor=CHART_TOKENS["ink"],
        linewidth=0.6,
        ax=ax,
    )
    for patch in ax.patches:
        height = patch.get_height()
        if pd.isna(height) or height <= 0:
            continue
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height + metrics_to_plot["valor"].max() * 0.015,
            case_label(height),
            ha="center",
            va="bottom",
            fontsize=8,
            color=CHART_TOKENS["ink"],
        )
    apply_case_formatter(ax.yaxis)
    ax.set_xlabel("Cenário de modelagem")
    ax.set_ylabel("Erro em casos semanais")
    ax.legend(
        title="Métrica",
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        ncol=2,
        borderaxespad=0,
    )
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "model_comparison_metrics.png",
        "Comparação dos cenários de regressão",
        "Quanto menor o erro, melhor a previsão de casos na semana seguinte.",
    )

    plot_importance = family_importance.copy()
    plot_importance["cenario_label"] = plot_importance["cenario"].map(SCENARIO_LABELS)
    plot_importance["family_label"] = plot_importance["family"].map(FAMILY_LABELS)
    family_order = [
        "Memória epidemiológica",
        "Clima",
        "Pressão urbana",
        "Vulnerabilidade social",
        "Saneamento e entorno",
    ]
    scenario_palette = {
        "Baseline atual": COLOR_FAMILIES["blue"]["mid"],
        "Operacional enriquecido": COLOR_FAMILIES["orange"]["base"],
        "Explicativo sem memória forte": COLOR_FAMILIES["olive"]["mid"],
    }

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(
        data=plot_importance,
        x="importance",
        y="family_label",
        hue="cenario_label",
        order=[
            family
            for family in family_order
            if family in plot_importance["family_label"].unique()
        ],
        palette=scenario_palette,
        edgecolor=CHART_TOKENS["ink"],
        linewidth=0.6,
        ax=ax,
    )
    ax.set_xlabel("Importância agregada no Random Forest")
    ax.set_ylabel("Família de variáveis")
    ax.legend(
        title="Cenário",
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        ncol=3,
        borderaxespad=0,
    )
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "feature_family_importance.png",
        "Importância das famílias de indexadores",
        "Soma das importâncias das variáveis por família em cada cenário de modelagem.",
    )


def print_model_comparison(results: list[dict[str, Any]]) -> pd.DataFrame:
    comparison = pd.DataFrame([result["metrics"] for result in results])
    baseline = comparison.loc[comparison["cenario"] == "Baseline atual"].iloc[0]
    comparison["delta_rmse_vs_baseline_pct"] = (
        (comparison["rmse"] - baseline["rmse"]) / baseline["rmse"]
    ) * 100
    comparison["delta_mae_vs_baseline_pct"] = (
        (comparison["mae"] - baseline["mae"]) / baseline["mae"]
    ) * 100

    columns = [
        "cenario",
        "n_features",
        "n_train",
        "n_test",
        "mse",
        "rmse",
        "mae",
        "r2",
        "delta_rmse_vs_baseline_pct",
        "delta_mae_vs_baseline_pct",
    ]
    print("\nMetricas lado a lado:")
    print(comparison[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return comparison


def print_top_importances(result: dict[str, Any], rows: int = 12) -> None:
    print(f"\nPrincipais variaveis - {result['name']}:")
    print(
        result["importance_frame"][["feature", "family", "importance"]]
        .head(rows)
        .to_string(index=False)
    )


def print_family_story(results: list[dict[str, Any]]) -> pd.DataFrame:
    family_importance = pd.concat(
        [summarize_family_importance(result) for result in results],
        ignore_index=True,
    )
    print("\nImportancia agregada por familia de fatores:")
    print(
        family_importance.sort_values(["cenario", "importance"], ascending=[True, False])
        .to_string(index=False)
    )
    return family_importance


def print_isolated_predictions(operational_result: dict[str, Any]) -> dict[str, Any]:
    predictions_frame = operational_result["predictions_frame"]
    example = predictions_frame.sort_values("erro_abs").iloc[0]
    print("\nPredicao isolada com linha real de teste:")
    print(
        f"Para {example['municipio']} ({example['uf']}) na semana "
        f"{pd.Timestamp(example['week_start']).date()}, o valor real da semana seguinte foi "
        f"{example['casos_next_week']:.0f} casos e o modelo previu "
        f"{example['previsto']:.0f} casos."
    )
    print(
        "Conclusao: a predicao operacional usa uma fotografia atrasada da epidemia, "
        "do clima e da estrutura urbana para estimar o risco numerico da proxima semana."
    )
    return {
        "tipo": "linha_real_teste",
        "municipio": example["municipio"],
        "uf": example["uf"],
        "week_start": str(pd.Timestamp(example["week_start"]).date()),
        "casos_next_week": float(example["casos_next_week"]),
        "previsto": float(example["previsto"]),
        "erro_abs": float(example["erro_abs"]),
    }


def print_simulated_prediction(operational_result: dict[str, Any]) -> dict[str, Any]:
    x_test = operational_result["x_test"]
    test_data = operational_result["test_data"]
    available_features = operational_result["available_features"]
    categorical_features = operational_result["categorical_features"]
    model = operational_result["model"]

    simulated = x_test.median(numeric_only=True).to_frame().T
    for column in categorical_features:
        simulated[column] = test_data[column].mode().iloc[0]

    high_risk_columns = [
        "rain_sum_4w",
        "hot_wet_index",
        "dry_then_rain_index",
        "casos_lag_1",
        "Rt_lag_1",
        "p_rt1_lag_1",
        "urban_density",
        "household_precarity_index",
    ]
    for column in high_risk_columns:
        if column in simulated.columns:
            simulated[column] = x_test[column].quantile(0.75)
    if "pct_esgoto_rede" in simulated.columns:
        simulated["pct_esgoto_rede"] = x_test["pct_esgoto_rede"].quantile(0.25)

    simulated_prediction = model.predict(simulated[available_features])[0]
    print("\nPredicao ficticia com dados simulados:")
    print(
        "Em um cenario de calor e chuva acumulada, memoria epidemiologica alta, "
        "pressao urbana elevada e saneamento fragil, o modelo operacional estimou "
        f"{simulated_prediction:.0f} casos na semana seguinte."
    )
    return {
        "tipo": "cenario_simulado",
        "municipio": "perfil sintetico",
        "uf": str(simulated.get("uf", pd.Series([""])).iloc[0]) if "uf" in simulated else "",
        "week_start": "",
        "casos_next_week": float("nan"),
        "previsto": float(simulated_prediction),
        "erro_abs": float("nan"),
    }


def save_real_vs_predicted(operational_result: dict[str, Any]) -> None:
    use_chart_theme()
    predictions_frame = operational_result["predictions_frame"]
    plot_frame = predictions_frame.copy()
    plot_frame["real_log"] = np.log1p(plot_frame["casos_next_week"])
    plot_frame["previsto_log"] = np.log1p(plot_frame["previsto"])
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.scatterplot(
        data=plot_frame,
        x="real_log",
        y="previsto_log",
        color=COLOR_FAMILIES["blue"]["mid"],
        edgecolor=COLOR_FAMILIES["blue"]["dark"],
        linewidth=0.35,
        alpha=0.55,
        ax=ax,
    )
    max_value = max(
        predictions_frame["casos_next_week"].max(),
        predictions_frame["previsto"].max(),
    )
    ax.plot(
        [0, np.log1p(max_value)],
        [0, np.log1p(max_value)],
        color=CHART_TOKENS["ink"],
        linestyle=":",
        linewidth=1.2,
    )
    set_log1p_case_axis(ax, "x", float(max_value))
    set_log1p_case_axis(ax, "y", float(max_value))
    ax.set_xlabel("Casos reais na próxima semana")
    ax.set_ylabel("Casos previstos pelo modelo")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=CHART_TOKENS["ink"],
                linestyle=":",
                label="Linha ideal: previsto = real",
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        borderaxespad=0,
    )
    save_chart(
        fig,
        ax,
        FIGURES_DIR / "real_vs_predicted.png",
        "Casos reais e previstos na semana seguinte",
        "Modelo operacional enriquecido; eixos em log1p para mostrar semanas comuns e surtos.",
    )


def export_support_tables(
    comparison: pd.DataFrame,
    family_importance: pd.DataFrame,
    prediction_examples: list[dict[str, Any]],
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(TABLES_DIR / "model_comparison_metrics.csv", index=False, encoding="utf-8")
    family_importance.to_csv(
        TABLES_DIR / "feature_family_importance.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame(prediction_examples).to_csv(
        TABLES_DIR / "prediction_examples.csv",
        index=False,
        encoding="utf-8",
    )
    print(f"Tabelas auxiliares salvas em: {TABLES_DIR}")


def save_pipeline_summary(summary: dict[str, Any]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Resumo do pipeline salvo em: {PIPELINE_SUMMARY_PATH}")


def train_evaluate_and_predict(dataset: pd.DataFrame) -> dict[str, Any]:
    print_section("9. Machine Learning - Regressao Random Forest")
    print(
        "Justificativa do modelo: o Random Forest Regressor foi escolhido porque "
        "captura relacoes nao lineares entre clima, densidade urbana e infraestrutura, "
        "sem exigir que a historia da dengue seja representada por uma reta simples."
    )
    print(
        "Alvo operacional: `casos_next_week`, portanto a pergunta deixa de ser "
        "explicar a semana atual e passa a antecipar a proxima semana epidemiologica."
    )
    print(
        "Decisao metodologica: o modelo operacional usa uma selecao enriquecida "
        "mais parcimoniosa; o modelo explicativo recebe a familia completa de "
        "indexadores para investigar o furo no balde."
    )
    print(
        "Interpretacao: o RMSE indica o erro medio em escala de casos semanais; "
        "o R2 resume quanto da variacao dos casos foi explicada pelas variaveis usadas."
    )

    categorical_features = ["uf"]
    results = [
        train_model_scenario(
            "Baseline atual",
            dataset,
            baseline_numeric_features(),
            categorical_features,
        ),
        train_model_scenario(
            "Operacional enriquecido",
            dataset,
            enriched_numeric_features(),
            categorical_features,
        ),
        train_model_scenario(
            "Explicativo sem memoria forte",
            dataset,
            explanatory_numeric_features(),
            categorical_features,
        ),
    ]

    split_week = results[0]["metrics"]["split_week"]
    print(f"Periodo de treino: ate {split_week}")
    print(
        "Amostras: "
        f"{results[0]['metrics']['n_train']} treino | {results[0]['metrics']['n_test']} teste"
    )

    comparison = print_model_comparison(results)
    for result in results:
        print_top_importances(result)
    family_importance = print_family_story(results)

    operational_result = results[1]
    prediction_examples = [
        print_isolated_predictions(operational_result),
        print_simulated_prediction(operational_result),
    ]
    save_real_vs_predicted(operational_result)
    save_model_comparison_figures(comparison, family_importance)
    export_support_tables(comparison, family_importance, prediction_examples)
    return {
        "comparison": comparison,
        "family_importance": family_importance,
        "prediction_examples": prediction_examples,
        "results": results,
    }


def run_pipeline() -> pd.DataFrame:
    engine = create_database_engine()
    prepare_database(engine, reset=True)
    SessionLocal = sessionmaker(bind=engine, future=True)
    cutoff_dates: dict[str, date]

    with SessionLocal() as session:
        fetch_and_store_municipalities(session)
        fetch_and_store_infodengue(session)
        latest_info_week = get_common_latest_infodengue_week_start(session)
        cutoff_dates = calculate_aligned_cutoffs(
            latest_info_week,
            latest_complete_weather_date(),
        )
        print("\nCortes temporais alinhados:")
        print(
            "- Ultima semana InfoDengue comum as capitais: "
            f"{format_date_br(latest_info_week)}."
        )
        print(
            "- Corte analitico com clima completo: "
            f"{format_date_br(cutoff_dates['analysis_cutoff_week_start'])}."
        )
        print(
            "- Ultima semana esperada com alvo futuro observado: "
            f"{format_date_br(cutoff_dates['training_cutoff_week_start'])}."
        )
        fetch_and_store_ibge_indicators(session)
        fetch_and_store_weather(
            session,
            end_date=cutoff_dates["analysis_cutoff_week_end"],
        )

    dataset = build_final_dataset(
        engine,
        analysis_cutoff_week_start=cutoff_dates["analysis_cutoff_week_start"],
    )
    show_required_eda(dataset)
    save_required_figures(dataset)
    explain_analytical_reasoning(dataset)
    model_outputs = train_evaluate_and_predict(dataset)
    labeled_dataset = dataset.dropna(subset=["casos_next_week"])
    training_cutoff = pd.to_datetime(labeled_dataset["week_start"]).max().date()
    summary = {
        "generated_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
        "period_label": dataset_period_label(dataset),
        "start_year": DEFAULT_START_YEAR,
        "requested_end_year": DEFAULT_END_YEAR,
        "analysis_cutoff_week_start": cutoff_dates["analysis_cutoff_week_start"],
        "analysis_cutoff_week_end": cutoff_dates["analysis_cutoff_week_end"],
        "training_cutoff_week_start": training_cutoff,
        "latest_weather_available_date": cutoff_dates["latest_weather_available_date"],
        "rows": int(dataset.shape[0]),
        "columns": int(dataset.shape[1]),
        "municipalities": int(dataset["ibge_code"].nunique()),
        "model_metrics": model_outputs["comparison"].to_dict(orient="records"),
        "final_dataset_path": str(FINAL_DATASET_PATH),
        "figures_dir": str(FIGURES_DIR),
        "tables_dir": str(TABLES_DIR),
    }
    save_pipeline_summary(summary)
    return dataset


def main() -> None:
    print_section("Projeto Dengue - ETL, EDA e Regressao")
    print(
        "Pergunta de Ciencia de Dados: e possivel prever o numero semanal de casos "
        "de dengue da proxima semana nas capitais brasileiras a partir de clima, "
        "saneamento, pressao urbana, vulnerabilidade e memoria epidemiologica?"
    )
    print(
        "Tipo de problema: Regressao, pois a variavel-alvo e numerica "
        "(`casos_next_week`, casos semanais notificados na semana seguinte)."
    )
    run_pipeline()
    print_section("Pipeline finalizado")
    print(f"CSV final: {FINAL_DATASET_PATH}")
    print(f"Banco SQLite: {DATABASE_PATH}")
    print(f"Graficos: {FIGURES_DIR}")
    print(f"Tabelas: {TABLES_DIR}")
    print(f"Resumo: {PIPELINE_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
