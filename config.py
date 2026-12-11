r"""Central data-path configuration for the Weather_Electricity pipeline.

Raw datasets live under one data root (default E:\Datasets):
    <DATA_ROOT>/HomeA-electrical/HomeA/<year>/HomeA-meter2_<year>.csv
    <DATA_ROOT>/HomeA-weather/HomeA/homeA<year>.csv

Override the data root (highest priority first):
    1. CLI argument:   python 01_preprocess.py --data-root "F:\MyData"
    2. Env variable:   set HOMEA_DATA_ROOT=F:\MyData
    3. Default:        E:\Datasets

Intermediate processed files (parquet/csv) default to <project>/data/processed
and can be moved with --processed-dir or HOMEA_PROCESSED_DIR.

Hadoop location (needed by PySpark on Windows) works the same way:
    1. CLI argument:   --hadoop-home "C:\hadoop"
    2. Env variable:   set HOMEA_HADOOP_HOME=C:\hadoop
    3. Default:        D:\Softwares\hadoop-3.3.6
Importing this module sets HADOOP_HOME and adds its bin folder to PATH.
"""
import argparse
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = r"E:\Datasets"
DEFAULT_PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DEFAULT_HADOOP_HOME = r"D:\Softwares\hadoop-3.3.6"

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--data-root", default=None)
_parser.add_argument("--processed-dir", default=None)
_parser.add_argument("--hadoop-home", default=None)
_args, _remaining = _parser.parse_known_args(sys.argv[1:])
# Strip our own flags so they do not leak into other argument parsers.
sys.argv = sys.argv[:1] + _remaining

DATA_ROOT = Path(_args.data_root or os.environ.get("HOMEA_DATA_ROOT") or DEFAULT_DATA_ROOT)
HADOOP_HOME = str(Path(_args.hadoop_home or os.environ.get("HOMEA_HADOOP_HOME") or DEFAULT_HADOOP_HOME))
os.environ["HADOOP_HOME"] = HADOOP_HOME
_hadoop_bin = os.path.join(HADOOP_HOME, "bin")
if _hadoop_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _hadoop_bin + os.pathsep + os.environ.get("PATH", "")

PROCESSED_DIR = Path(_args.processed_dir or os.environ.get("HOMEA_PROCESSED_DIR") or DEFAULT_PROCESSED_DIR)

ELECTRICAL_DIR = DATA_ROOT / "HomeA-electrical" / "HomeA"
WEATHER_DIR = DATA_ROOT / "HomeA-weather" / "HomeA"

HOURLY_CLEAN_PARQUET = PROCESSED_DIR / "homeA_hourly_clean.parquet"
HOURLY_CLEAN_CSV = PROCESSED_DIR / "homeA_hourly_clean.csv"
# Unrepaired merge (keeps the corrupted 2015-06-01 20:00 spike); used only by the
# faithful base-paper baseline in 02_baseline_mining.py.
HOURLY_RAW_PARQUET = PROCESSED_DIR / "homeA_hourly_raw.parquet"
# Plausible range for an hourly-mean appliance reading (kW); values outside it are
# treated as sensor corruption and repaired in 01_preprocess.py.
APPLIANCE_KW_MIN = 0.0
APPLIANCE_KW_MAX = 50.0
# Metering-outage detection: hours where all 11 circuits together draw less than
# OUTAGE_TOTAL_KW_MAX (fridge included) for at least OUTAGE_MIN_HOURS in a row are
# logger/meter outages, not vacancy. Every calendar day touched by such a run is
# dropped from the clean dataset (01_preprocess.py). The raw parquet keeps them.
OUTAGE_TOTAL_KW_MAX = 0.03
OUTAGE_MIN_HOURS = 24
OUTAGE_LOG_CSV = None  # set below once PROCESSED_DIR is known
DISCRETIZED_CLUSTERED_PARQUET = PROCESSED_DIR / "homeA_discretized_clustered.parquet"
ENHANCED_CLUSTERED_PARQUET = PROCESSED_DIR / "homeA_enhanced_clustered.parquet"
OUTAGE_LOG_CSV = PROCESSED_DIR / "outage_days_removed.csv"


def meter_csv(year, meter=2):
    """Path to an electrical meter CSV for one year."""
    return ELECTRICAL_DIR / str(year) / f"HomeA-meter{meter}_{year}.csv"


def weather_csv(year):
    """Path to the hourly weather CSV for one year."""
    return WEATHER_DIR / f"homeA{year}.csv"
