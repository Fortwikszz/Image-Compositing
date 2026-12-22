"""Decode Google Forms blind user-study responses using outputs/user_study/answer_key.json.

Usage:
  1) Export your Google Form responses as CSV (Responses -> Download responses .csv)
     and save it as e.g. data/survey_responses.csv.
  2) Run:
       python scripts/tally_survey.py data/survey_responses.csv
  Generates outputs/tables/user_study_results.csv and outputs/user_study/user_study_chart.png.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
KEY_PATH = ROOT / "outputs" / "user_study" / "answer_key.json"
OUT_CSV = ROOT / "outputs" / "tables" / "user_study_results.csv"
OUT_PLOT = ROOT / "outputs" / "user_study" / "user_study_chart.png"

METHOD_LABELS = {
    "alpha_raw": "Alpha Feather (Raw)",
    "alpha_harm": "Alpha Feather + Lab Harm.",
    "poisson_raw": "Poisson NORMAL (Raw)",
    "poisson_harm": "Poisson NORMAL + Lab Harm.",
}


def extract_choice(val: object) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip().upper()
    m = re.search(r"\b([ABCD])\b", s)
    if m:
        return m.group(1)
    if s and s[0] in "ABCD":
        return s[0]
    return None


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/tally_survey.py path/to/google_form_responses.csv")

    csv_path = Path(sys.argv[1])
    answer_key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    pair_ids = list(answer_key.keys())

    df = pd.read_csv(csv_path)
    # Match columns containing Q1..Q5 or Pertanyaan 1..5 (fallback: columns 1..5 after Timestamp)
    q_cols = []
    for idx in range(1, len(pair_ids) + 1):
        matches = [
            c for c in df.columns
            if re.search(rf"(?:q\s*{idx}|pertanyaan\s*{idx}|gambar\s*{idx}|pasangan\s*{idx})", str(c), re.IGNORECASE)
        ]
        if matches:
            q_cols.append(matches[0])

    if len(q_cols) != len(pair_ids):
        # Fallback: skip Timestamp / Nama columns and take first 5 columns whose values look like Opsi A/B/C/D
        candidate_cols = [
            c for c in df.columns
            if df[c].dropna().map(lambda v: extract_choice(v) is not None).mean() > 0.7
        ]
        if len(candidate_cols) < len(pair_ids):
            raise SystemExit(
                f"Could not auto-detect {len(pair_ids)} question columns in {csv_path}. Columns: {list(df.columns)}"
            )
        q_cols = candidate_cols[: len(pair_ids)]

    n_resp = len(df)
    print(f"Loaded {n_resp} respondents from {csv_path}")
    print(f"Detected question columns: {q_cols}\n")

    rows = []
    totals = {m: 0 for m in METHOD_LABELS}
    for pid, col in zip(pair_ids, q_cols):
        counts = {m: 0 for m in METHOD_LABELS}
        for val in df[col]:
            choice = extract_choice(val)
            if choice and choice in answer_key[pid]:
                mkey = answer_key[pid][choice]
                counts[mkey] += 1
                totals[mkey] += 1
        rows.append({"pair": pid, **{METHOD_LABELS[k]: v for k, v in counts.items()}})

    rows.append({"pair": "TOTAL", **{METHOD_LABELS[k]: v for k, v in totals.items()}})
    res_df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT_CSV, index=False)
    print(res_df.to_string(index=False))

    # Plot total votes bar chart
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
    names = list(METHOD_LABELS.values())
    vals = [totals[k] for k in METHOD_LABELS]
    bars = ax.bar(names, vals, color=["#e76f9a", "#f4a261", "#457b9d", "#2a9d8f"])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, str(v), ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Jumlah Suara (Votes)")
    ax.set_title(f"Hasil Penilaian Subyektif Buta (n = {n_resp} Responden, {len(pair_ids)} Pasangan)")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_PLOT, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved table to {OUT_CSV} and chart to {OUT_PLOT}")


if __name__ == "__main__":
    main()
