# write the confirmed answer key for a city
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from missingpaths import setup_environment
from missingpaths.labels import confirmed
from missingpaths.rebuild import common as C


def main(city):
    lab, gaps = confirmed.relabel(city)
    d = C.interim(city)
    lab.to_parquet(d / f"{city}_labels.parquet")
    gaps.to_file(d / f"{city}_gaps.gpkg", layer="gaps", driver="GPKG")
    s = confirmed.summary(lab, gaps)
    C.write_json(C.tables() / f"{city}_clean_label_summary.json", s)
    C.log("confirmed_key", "positives", s["usable_labels"].get("positive", 0), area=city,
          note=json.dumps(s["usable_labels"]))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    setup_environment()
    main(sys.argv[1] if len(sys.argv) > 1 else "vienna")
