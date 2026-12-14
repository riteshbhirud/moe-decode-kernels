"""The published tables must be exactly what the committed JSON gives."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_tables_match_json():
    r = subprocess.run([sys.executable, str(ROOT / "bench/make_tables.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
