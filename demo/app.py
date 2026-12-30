"""Dashboard on sample data, for a public deployment.

Visitors can add listed stocks, which demo/load.py fetches without an API key. Run with
``streamlit run demo/app.py`` from the repository root.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["FINAGENT_DEMO"] = "1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "web_app.py"), run_name="__main__")
