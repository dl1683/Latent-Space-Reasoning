"""Historical WSP entry point. Use the single D2-v4 runner in wsp/wsp_arm.py."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("wsp") / "wsp_arm.py"), run_name="__main__")
