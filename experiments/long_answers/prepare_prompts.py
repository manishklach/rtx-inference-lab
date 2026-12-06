"""Prepare published SVG prompt and the two fixed text-only prompts."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
URL = "https://axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090/axel-engine-pelican-proof.zip"
with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=30).read())) as archive:
    svg = archive.read(next(n for n in archive.namelist() if n.endswith("prompt.txt"))).decode().strip()
prompts = {
    "svg": svg,
    "prose": "Write a complete original long-form magazine feature of about 5,000 words titled The Last Night Train. Follow an overnight rail journey through three towns, weaving the observations of a conductor, a passenger and a station worker into one coherent narrative. Use eight titled sections with distinct scenes and a resolved ending. Write the finished article itself; do not outline it or discuss the assignment.",
    "code": "Write a complete, substantial Python 3 standard-library program for processing JSON-lines sensor readings. Each input record has a UTC timestamp, station, metric and numeric value. Include a command-line interface, streaming validation, per-station hourly aggregation, counts of malformed records, deterministic JSON and CSV reports, documentation with examples, and a comprehensive unittest suite callable with --self-test. Handle empty files, ties, missing fields, timezone offsets, nonfinite values and unsorted input. Return one full runnable Python file, with no Markdown fences or commentary.",
}
(HERE / "prompts.json").write_text(json.dumps(prompts, indent=2)+"\n", encoding="utf-8")
