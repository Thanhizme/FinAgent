"""Write the AI analyses shown with the sample data. Needs GEMINI_API_KEY in .env.

Run ``python scripts/build_sample_analysis.py AAPL FPT AAPL:MSFT`` after
build_sample_data.py, so the text matches the figures. A pair is ``ticker:peer``.
"""

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["FINAGENT_DEMO"] = "1"  # Read the sample, never the user's own workspace.

from dotenv import load_dotenv  # noqa: E402

from finagent.dashboard import data  # noqa: E402
from finagent.dashboard.views import ai_analysis  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selections", nargs="+", type=str.upper)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    for selection in args.selections:
        ticker, _, peer = selection.partition(":")
        report = ai_analysis._generate(ticker, peer or None)
        sections = {k: report[k] for k in ai_analysis.SECTIONS if k in report and (peer or k != "peer_comparison")}
        failed = [k for k, text in sections.items() if not text or text.startswith("Error generating")]
        if failed:
            sys.exit(f"{selection}: no text for {', '.join(failed)}. Nothing was saved.")
        result = {
            "ticker": ticker, "peer": peer or None, "model": ai_analysis.MODEL,
            "written": date.today().isoformat(),
            "data_to": f"{data.prices(ticker)['date'].iloc[-1]:%Y-%m-%d}",
            "sections": sections,
        }
        path = data.SAMPLE_DIR / f"analysis_{'_'.join(filter(None, (ticker, peer)))}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {path.name}")


if __name__ == "__main__":
    main()
