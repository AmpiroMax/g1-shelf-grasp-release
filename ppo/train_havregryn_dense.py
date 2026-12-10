"""Launch the documented three-neighbor full-reward PPO run for havregryn."""
import argparse
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("descartes", "bohr"))
    host = parser.parse_args().host
    runtime = Path(__file__).parent / "runtime"
    subprocess.run([sys.executable, str(runtime / "run_full_expert.py"), host, "havregryn"], check=True)
