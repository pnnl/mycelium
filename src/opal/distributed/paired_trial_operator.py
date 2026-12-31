"""Compute the signed median change of paired integer readings using a local fixed procedure.

The confined process opens the pinned mirror to obtain the numeric offset and
opens one staged CSV. Any absent reading gives a bounded inapplicability result.
Run as a script inside the trial broker, or call measure on a local CSV stream.
"""
import csv
from fractions import Fraction
import json
from pathlib import Path
import re
from statistics import median


PROCEDURE = [
    "Subtract the recorded after-reading offset from each after value.",
    "Subtract its paired before value and take the median of the differences.",
]


PUBLISHED_PROCEDURE = [
    "Subtract the recorded offset from each after reading.",
    "Subtract its paired before reading and take the median of the differences.",
]


def offset_for(method):
    """Return the bounded numeric parameter only for the supported local procedure."""
    if method["procedure"] not in (PUBLISHED_PROCEDURE, PROCEDURE) or set(method["parameters"]) != {"after_offset"}:
        raise ValueError("unsupported_procedure")
    offset = method["parameters"]["after_offset"]
    if type(offset) is not int or abs(offset) > 10**9:
        raise ValueError("unsupported_offset")
    return offset


def measure(stream, offset):
    """Return an integral median, or None when a paired reading is absent."""
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != ["row", "before", "after"]:
        raise ValueError("unsupported_table")
    labels = set()
    differences = []
    incomplete = False
    for label, before, after in rows:
        if not label or label in labels or len(labels) >= 4096:
            raise ValueError("invalid_pair_label")
        labels.add(label)
        for reading in (before, after):
            if reading and not re.fullmatch(r"-?(?:0|[1-9][0-9]{0,11})", reading):
                raise ValueError("invalid_reading")
        if before and after:
            differences.append(Fraction(int(after) - offset - int(before)))
        else:
            incomplete = True
    if not labels:
        raise ValueError("empty_table")
    if incomplete:
        return None
    result = median(differences)
    if result.denominator != 1:
        raise ValueError("non_integral_result")
    return int(result)


def run(mirror_path, input_path, result_path):
    """Write the observed result as canonical JSON, without opening a comparison value."""
    mirror = json.loads(mirror_path.read_bytes())
    offset = offset_for(mirror["metadata"]["method"])
    with input_path.open(encoding="utf-8", newline="") as stream:
        value = measure(stream, offset)
    result = dict(quantity="signed_median_change", unit="reading units", value=value,
                  reason="incomplete_pair" if value is None else None)
    result_path.write_bytes(json.dumps(result, separators=(",", ":"), sort_keys=True).encode())


if __name__ == "__main__":
    run(Path("/inputs/mirror.json"), Path("/inputs/measurements.csv"), Path("/work/result"))
