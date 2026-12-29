"""Check a train/val/test split for leakage that a name comparison misses.

Comparing compound NAMES across splits is not enough. This dataset has three
groups of names that are the same molecule, so their Uni-Mol vectors are
byte-identical:

    Valproic acid / Divalproex Sodium
    Sodium Phenylbutyrate / Benzenebutyric acid
    Tubastatin A / Tubastatin A HCl / Tubastatin A TFA

If one member is in train and another in test, a name check reports zero
overlap while the model is in fact being tested on a structure it has already
been trained on. This script compares STRUCTURES, not names.

    ~/anaconda3/bin/python analysis/check_split_leakage.py <split.csv> [...]

The CSV needs a compound column and a split column; the names are guessed and
printed, so if the guess is wrong the script says so and lists the columns.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import drug_conditioning as dc

COMPOUND_HINTS = ["compound", "drug", "perturbation", "pert", "treatment"]
SPLIT_HINTS = ["split", "subset", "set", "fold", "partition"]
CONTROLS = {"Vehicle", "No stim", "control", "DMSO"}


def pick_column(df, hints, what):
    for h in hints:
        for c in df.columns:
            if h == str(c).strip().lower():
                return c
    for h in hints:
        for c in df.columns:
            if h in str(c).strip().lower():
                return c
    raise SystemExit(
        f"cannot find the {what} column. Columns present: {list(df.columns)}"
    )


def structure_groups(table):
    """Map each compound name to an id shared by every identical vector."""
    vals = table.to_numpy(dtype=np.float32)
    seen, groups = {}, {}
    for name, row in zip(table.index, vals):
        key = row.tobytes()
        groups[name] = seen.setdefault(key, len(seen))
    return groups


def check(path, table, groups):
    print("\n" + "=" * 68)
    print(path)
    print("=" * 68)

    df = pd.read_csv(path)
    ccol = pick_column(df, COMPOUND_HINTS, "compound")
    scol = pick_column(df, SPLIT_HINTS, "split")
    print(f"  reading compound from {ccol!r}, split from {scol!r}")

    df[ccol] = df[ccol].astype(str).str.strip()
    df[scol] = df[scol].astype(str).str.strip().str.lower()

    sets = {s: set(g[ccol]) for s, g in df.groupby(scol)}
    for s in sorted(sets):
        print(f"  {s:<6} {len(sets[s]):>4} compounds")

    names = sorted(sets)
    bad = 0

    print("\n  BY NAME")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared = (sets[a] & sets[b]) - CONTROLS
            flag = "LEAK" if shared else "ok  "
            print(f"    {flag}  {a} vs {b}: {len(shared)} shared")
            if shared:
                bad += 1
                for n in sorted(shared):
                    print(f"            {n}")

    print("\n  BY STRUCTURE")
    missing = set()
    gsets = {}
    for s, members in sets.items():
        g = set()
        for n in members:
            if n in CONTROLS:
                continue
            if n in groups:
                g.add(groups[n])
            else:
                missing.add(n)
        gsets[s] = g

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared = gsets[a] & gsets[b]
            flag = "LEAK" if shared else "ok  "
            print(f"    {flag}  {a} vs {b}: {len(shared)} shared structures")
            if shared:
                bad += 1
                inv = {}
                for n, gid in groups.items():
                    inv.setdefault(gid, []).append(n)
                for gid in sorted(shared):
                    here = [n for n in inv[gid]
                            if n in sets[a] or n in sets[b]]
                    print(f"            same molecule: {', '.join(sorted(here))}")

    if missing:
        print(f"\n  NOT IN THE UNI-MOL TABLE ({len(missing)}), "
              "not structure-checked:")
        for n in sorted(missing):
            print(f"      {n}")

    print(f"\n  verdict: {'LEAKAGE FOUND' if bad else 'no leakage detected'}")
    return bad


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    table = dc.load_drug_table()
    groups = structure_groups(table)
    n_names, n_structs = len(groups), len(set(groups.values()))
    print(f"Uni-Mol table: {n_names} names, {n_structs} distinct structures "
          f"({n_names - n_structs} duplicate names)")

    total = sum(check(p, table, groups) for p in sys.argv[1:])
    print("\n" + "=" * 68)
    print("LEAKAGE FOUND" if total else "All splits clean.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
