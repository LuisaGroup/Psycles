"""Combine masked traversal epochs from one partition directory into a placement hint."""

import argparse
import json
from pathlib import Path


def collect(log):
    header = sizes = pending = None
    totals = []
    with log.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if "PSYCLES_PART_HEAT_JSON=" in line:
                row = json.loads(line.split("PSYCLES_PART_HEAT_JSON=", 1)[1])
                ident = (row["signature"], row["cells"], row["records"])
                counts = row["queries"]
                if (row["version"] != 1 or pending is not None or
                        not all(type(x) is int and 0 <= x < 2**64 for x in ident) or
                        not 0 < len(counts) == len(row["sizes"]) == ident[1] <= ident[2] < 2**32 or
                        not all(type(x) is int and x > 0 for x in row["sizes"]) or
                        sum(row["sizes"]) != ident[2] or
                        not all(type(x) is int and x >= 0 for x in counts)):
                    raise ValueError("Invalid heat record or missing batch totals")
                if header is None:
                    header, sizes = ident, row["sizes"]
                    totals = [0] * len(counts)
                if ident != header or sizes != row["sizes"]:
                    raise ValueError("Mixed partition directories")
                pending = counts
            elif "PSYCLES_BATCH_PART_JSON=" in line:
                batch = json.loads(line.split("PSYCLES_BATCH_PART_JSON=", 1)[1])
                if not batch.get("bank_mask"):
                    continue
                if (pending is None or batch["cells"] != len(pending) or batch["slots"] != len(pending)
                        or sum(pending) != batch["closest_page_tests"] + batch["shadow_page_tests"]):
                    raise ValueError("Logical page counts or epoch totals disagree")
                for i, count in enumerate(pending):
                    totals[i] += count
                pending = None
    if pending is not None or not 0 < sum(totals) < 2**64:
        raise ValueError("Incomplete, empty or overflowing heat capture")
    return header, totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    key, values = collect(opts.log)
    with opts.output.open("x", encoding="ascii") as output:
        print("PSYCLES_PART_HEAT_V1", *key, file=output)
        print(*values, file=output)
