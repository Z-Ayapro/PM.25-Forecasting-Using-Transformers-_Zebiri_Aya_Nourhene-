"""Constants shared by all modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
BINOME_ID = "BXX-YY"                       # placeholder until the real ID is known
RESULTS = ROOT / "results" / BINOME_ID
AUX, FIGS = RESULTS / "auxiliary", ROOT / "reports/figures"
MODEL_ID, MODEL_GROUP, SEED = "transformer_pm25", "G19", 42

TEST_START = "2024-12-13"                  # first target date of the test period
PM_LOW, PM_HIGH = 0.0, 500.0               # valid range is open: 0 < PM2.5 < 500 (protocol 5.1)
MAX_MATCH_DEG = 0.25                       # station -> satellite point (protocol 5.3.4)
MIN_VALID_DAYS = 30
SITE_KM = 1.0                              # closer stations are one site (renamed or co-located devices)

GASES = ["NO2", "CO", "O3"]
WEATHER = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
PREDICTORS = ["AOD"] + GASES + WEATHER
VARIABLES = ["pm25"] + PREDICTORS
UNITS = dict(pm25="µg/m³", AOD="dimensionless", NO2="mol/m²", CO="mol/m²", O3="mol/m²", temperature_celsius="°C", pressure_mb="hPa", wind_u="m/s", wind_v="m/s")
