"""Offline catalogue data-quality inventory, with optional live snapshot refresh."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from agent.guards import normalize
from tix.schemas import Product

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "snapshot_real.json"
DEFAULT_CSV = ROOT / "outputs" / "catalog_audit.csv"


def _from_fixture(path: Path) -> list[Product]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    products = []
    for row in rows:
        parts = [x.strip() for x in row.get("category_path", "").split(">") if x.strip()]
        products.append(Product.from_raw({"id": row.get("id"), "name": row.get("name", ""),
            "price": row.get("price"), "price_before": row.get("price_before"),
            "brand": row.get("brand"), "category": parts[0] if parts else "",
            "subcategory": {"id": row.get("sub_id"), "name": parts[1]} if len(parts) > 1 else "",
            "subsubcategory": parts[2:]}))
    return products


def audit(products: list[Product]) -> tuple[dict, list[dict]]:
    by_name: dict[str, list[Product]] = defaultdict(list)
    findings = []
    for p in products:
        key = normalize(p.name)
        if key:
            by_name[key].append(p)
        if not p.path.strip():
            findings.append({"issue": "empty_category_path", "product": p,
                             "reason": "category path is empty"})
        if any(mark in p.name[:-1] for mark in ("؟", "?")):
            findings.append({"issue": "suspicious_name_punctuation", "product": p,
                             "reason": "question punctuation appears inside the product name; check for concatenated text"})
    shared = {name: rows for name, rows in by_name.items() if len(rows) > 1}
    for rows in shared.values():
        for p in rows:
            findings.append({"issue": "shared_name", "product": p,
                             "reason": f"normalized name shared by {len(rows)} products"})
    report = {"products": len(products),
              "empty_paths": sum(not p.path.strip() for p in products),
              "shared_names": len(shared),
              "products_in_shared_names": sum(len(rows) for rows in shared.values()),
              "suspicious_name_punctuation": sum(row["issue"] == "suspicious_name_punctuation" for row in findings),
              "findings": findings}
    return report, findings


def write_csv(findings: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["issue", "id", "name", "price", "brand", "category_path", "sub_id", "reason"])
        writer.writeheader()
        for item in findings:
            p = item["product"]
            writer.writerow({"issue": item["issue"], "id": p.id, "name": p.name, "price": p.price,
                             "brand": p.brand, "category_path": p.path, "sub_id": p.subcategory_id,
                             "reason": item["reason"]})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Audit catalogue category and duplicate-name quality")
    parser.add_argument("--fixture", type=Path, default=FIXTURE, help="Offline snapshot JSON; defaults to the scrubbed real fixture")
    parser.add_argument("--live", action="store_true", help="Load the current TIX API snapshot instead of the offline fixture")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    if args.live:
        from tix.catalog import Catalog
        from tix.client import TixClient
        catalog = Catalog(TixClient())
        if not catalog.load():
            raise SystemExit("Could not load the live catalogue snapshot")
        products = catalog.products
    else:
        products = _from_fixture(args.fixture)
    report, findings = audit(products)
    write_csv(findings, args.csv)
    print(f"Products: {report['products']}")
    print(f"Empty category paths: {report['empty_paths']} ({report['empty_paths'] / max(1, report['products']):.1%})")
    print(f"Names shared by multiple products: {report['shared_names']}")
    print(f"Products in shared-name groups: {report['products_in_shared_names']}")
    print(f"Names with suspicious internal question punctuation: {report['suspicious_name_punctuation']}")
    for issue in ("empty_category_path", "shared_name", "suspicious_name_punctuation"):
        print(f"\n{issue}:")
        for item in findings:
            if item["issue"] != issue:
                continue
            p = item["product"]
            print(f"id={p.id} | {p.name} | {p.path or '[empty path]'} | {item['reason']}")
    print(f"CSV exported: {args.csv}")


if __name__ == "__main__":
    main()
