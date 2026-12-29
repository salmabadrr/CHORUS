"""Tests for control handling in src/drug_conditioning.py.

Vehicle is the only control. No stim is excluded from the study, so it must
raise rather than be conditioned on. A Vehicle cell gets dose 0 and the
learnable null-compound vector in place of a Uni-Mol row.

    ~/anaconda3/bin/python analysis/test_null_compound.py

Needs the Uni-Mol parquet but NOT the model checkpoint, so it runs on CPU in
seconds.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import torch

import drug_conditioning as dc

results = []


def check(label, ok):
    results.append((label, ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")


def main():
    table = dc.load_drug_table()
    treated = [n for n in table.index[:2]]

    print("\nTEST 1  dose feature")
    print(f"  {'dose':<8}{'treated':>12}{'Vehicle':>12}")
    for d in ["10nM", "100nM", "1uM", "10uM"]:
        t = dc.dose_feature(d)
        v = dc.dose_feature(d, "Vehicle")
        print(f"  {d:<8}{t:>12.6f}{v:>12.6f}")
    check("Vehicle is 0.0 at every dose string",
          all(dc.dose_feature(d, "Vehicle") == 0.0
              for d in ["10nM", "100nM", "1uM", "10uM"]))
    check("treated doses are unchanged and increasing",
          [round(dc.dose_feature(d), 6) for d in ["10nM", "100nM", "1uM", "10uM"]]
          == [0.004321, 0.041393, 0.30103, 1.041393])

    print("\nTEST 2  lookup with a control in the batch")
    compounds = [treated[0], "Vehicle", treated[1]]
    doses = ["1uM", "10uM", "10nM"]
    x, mask = dc.lookup_drugs(table, compounds, doses, return_control_mask=True)
    print(f"  shape {tuple(x.shape)}  mask {mask.tolist()}")
    print(f"  dose column {[round(v, 6) for v in x[:, dc.EMBED_DIM].tolist()]}")
    check("mask marks exactly the Vehicle row", mask.tolist() == [False, True, False])
    check("Vehicle dose slot is 0", x[1, dc.EMBED_DIM].item() == 0.0)
    check("Vehicle compound slots are zero before forward",
          bool((x[1, :dc.EMBED_DIM] == 0).all()))

    print("\nTEST 3  the null vector reaches the output")
    cond = dc.DrugConditioner().eval()
    with torch.no_grad():
        out = cond(x, is_control=mask)
        out_nomask = cond(x)
    norms = out.norm(dim=1)
    print(f"  output norms {[round(v, 4) for v in norms.tolist()]}")
    print(f"  null_compound norm {cond.null_compound.norm().item():.3f} "
          f"(Uni-Mol radius {dc.UNIMOL_NORM})")
    check("every row still lands at TARGET_NORM",
          bool((norms - dc.TARGET_NORM).abs().max() < 0.01))
    check("control output differs from the zeros-passthrough output",
          not torch.allclose(out[1], out_nomask[1]))
    check("treated rows are untouched by the mask",
          torch.allclose(out[0], out_nomask[0]) and torch.allclose(out[2], out_nomask[2]))

    print("\nTEST 4  the null vector is trainable")
    cond2 = dc.DrugConditioner().train()
    cond2.zero_grad()
    cond2(x, is_control=mask).sum().backward()
    g = cond2.null_compound.grad
    reached = g is not None and bool(g.abs().sum() > 0)
    print(f"  gradient sum of abs: {0.0 if g is None else g.abs().sum().item():.6f}")
    check("gradient reaches null_compound", reached)

    print("\nTEST 5  refusals")
    for bad, why in [("No stim", "excluded compound"),
                     ("Vehicle", "control without the mask")]:
        try:
            dc.lookup_drugs(table, [bad], ["1uM"])
            check(f"{why} raises", False)
        except KeyError as e:
            print(f"  {bad!r}: {str(e)[:70]}")
            check(f"{why} raises", True)

    print("\n" + "=" * 60)
    for label, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    bad = [l for l, ok in results if not ok]
    print(f"\n{len(results) - len(bad)}/{len(results)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
