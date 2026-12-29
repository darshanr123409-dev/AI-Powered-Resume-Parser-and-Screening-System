from pathlib import Path
import runpy


def main() -> None:
    script = Path(__file__).resolve().parents[2] / "resune_purse.py"
    runpy.run_path(str(script), run_name="__main__")
