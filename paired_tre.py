"""Two independent readers, three biliary junctions and two fixed transforms per case."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from tre import load_json, compute_tre

SITES = ("P1", "P2", "P3")
METHODS = ("FHH", "T12")


def evaluate(folder):
    matrices = load_json(folder / "transforms.json")
    if set(matrices["transforms"]) != set(METHODS):
        raise ValueError("Provide both FHH and T12 in transforms.json")
    case = matrices.get("case_id")
    if not case or matrices.get("target") != "CBCT2":
        raise ValueError("Declare case_id and target CBCT2 for validation")
    readings = {}
    for index in (1, 2):
        points = load_json(folder / f"reader{index}.json")
        reader = points.get("reader_id")
        if not reader or reader in readings or points.get("case_id") != case:
            raise ValueError("Check case and distinct reader IDs")
        if points.get("target") != "CBCT2" or set(p["id"] for p in points["pairs"]) != set(SITES):
            raise ValueError("Require P1, P2 and P3 on CBCT2")
        readings[reader] = compute_tre(points, matrices)["results"]
    output = []
    for method in METHODS:
        errors = {}
        for reader, rows in readings.items():
            errors[reader] = {r["id"]: r["TRE_mm"] for r in rows if r["method"] == method}
            for site, error in errors[reader].items():
                output.append((case, method, "individual", reader, site, error))
            output.append((case, method, "reader_mean", reader, "", mean(errors[reader].values())))
        pooled = [mean(e[s] for e in errors.values()) for s in SITES]
        for site, error in zip(SITES, pooled):
            output.append((case, method, "site_mean", "", site, error))
        output.append((case, method, "patient_mean", "", "", mean(pooled)))
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rows, seen = [], set()
    for folder in args.folders:
        result = evaluate(folder)
        case = result[0][0]
        if case in seen:
            cli.error("Duplicate case")
        seen.add(case)
        rows.extend(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id","method","level","reader_id","junction","TRE_mm"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
