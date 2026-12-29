# utils.py – shared helper functions for the benchmark package
import datetime
import pathlib

def timestamp_suffix() -> str:
    """Return a short YYYYMMDD string for versioned filenames."""
    return datetime.datetime.now().strftime("%Y%m%d")

def output_path(name: str, ext: str) -> pathlib.Path:
    """Return a pathlib.Path inside the benchmark/outputs directory with a versioned suffix.

    Example: output_path('metrics', '.json') -> <project>/benchmark/outputs/metrics_v20231027.json
    """
    base_dir = pathlib.Path(__file__).parent / "outputs"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{name}_v{timestamp_suffix()}{ext}"
