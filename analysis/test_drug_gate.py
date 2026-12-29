"""Does DrugGate do what its docstring claims? Nine checks, no GPU needed.

The gate is one number, which makes it easy to believe and hard to notice
when it is wrong. A gate that is silently stuck open would quietly invalidate
every run that used it, and the symptom would look like a bad result rather
than a bug.

These tests need no checkpoint, no parquet and no GPU, so they run in seconds
on the laptop while the GPU is busy.

    ~/anaconda3/bin/python analysis/test_drug_gate.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import torch

import drug_conditioning as dc

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition)))
    print(f"  [{PASS if condition else FAIL}] {name}" + (f"   {detail}" if detail else ""))


def fake_slots(batch=4, seed=0):
    """A [CLS] slot and a drug vector, both at EpiAgent's own norm."""
    g = torch.Generator().manual_seed(seed)
    cls = torch.randn(batch, dc.EMBED_DIM, generator=g)
    drug = torch.randn(batch, dc.EMBED_DIM, generator=g)
    cls = cls * (dc.TARGET_NORM / cls.norm(dim=1, keepdim=True))
    drug = drug * (dc.TARGET_NORM / drug.norm(dim=1, keepdim=True))
    return cls, drug


cls, drug = fake_slots()

print("\n=== 1. a fresh gate leaves [CLS] untouched ===")
print("    This is the whole point. If it fails, the gate buys nothing.")
for mode in ("tanh", "linear", "tanh_per_dim"):
    out = dc.DrugGate(mode=mode)(cls, drug)
    check(f"{mode}: output is [CLS] exactly",
          torch.equal(out, cls),
          f"max |out - cls| = {(out - cls).abs().max():.2e}")

out = dc.DrugGate(mode="sigmoid")(cls, drug)
rel = ((out - cls).norm() / cls.norm()).item()
check("sigmoid: output is [CLS] to within 1%", rel < 0.01,
      f"relative difference {rel:.4%}, sigmoid(-6) = {torch.sigmoid(torch.tensor(-6.0)):.4f}")

print("\n=== 2. replace mode ignores [CLS] entirely ===")
out = dc.DrugGate(mode="replace")(cls, drug)
check("replace: output is the drug", torch.equal(out, drug))

print("\n=== 3. set_strength round-trips in every mode ===")
print("    The sweep is meaningless if a requested gate is not the gate used.")
for mode in ("tanh", "linear", "sigmoid", "tanh_per_dim"):
    ok, worst = True, 0.0
    for want in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
        gate = dc.DrugGate(mode=mode)
        gate.set_strength(want)
        got = gate.strength()
        worst = max(worst, abs(got - want))
        ok &= abs(got - want) < 1e-4
    check(f"{mode}: strength() returns what was set", ok, f"worst error {worst:.2e}")

print("\n=== 4. the two ends of the sweep are the arms we already ran ===")
print("    sigmoid at 1 must BE replace, tanh at 1 must be cls + drug.")
gate = dc.DrugGate(mode="sigmoid")
gate.set_strength(1.0)
out = gate(cls, drug)
check("sigmoid at 1.0 == replace", torch.allclose(out, drug, atol=1e-4),
      f"max |out - drug| = {(out - drug).abs().max():.2e}")

gate = dc.DrugGate(mode="tanh")
gate.set_strength(1.0)
out = gate(cls, drug)
check("tanh at 1.0 == cls + drug", torch.allclose(out, cls + drug, atol=1e-4),
      f"max |out - (cls+drug)| = {(out - cls - drug).abs().max():.2e}")

print("\n=== 5. tanh and linear compute the same slot at the same strength ===")
print("    They differ in how TRAINING moves them, not in what they compute.")
ok, worst = True, 0.0
for want in (0.05, 0.25, 0.5, 1.0):
    a, b = dc.DrugGate(mode="tanh"), dc.DrugGate(mode="linear")
    a.set_strength(want)
    b.set_strength(want)
    d = (a(cls, drug) - b(cls, drug)).abs().max().item()
    worst = max(worst, d)
    ok &= d < 1e-4
check("tanh and linear agree at every strength", ok, f"worst difference {worst:.2e}")

print("\n=== 6. what the gate does to the NORM of the slot ===")
print("    EpiAgent was pretrained on vectors at 13.39. Additive modes can")
print("    leave that range; the interpolation cannot. Reported, not asserted,")
print("    except the sigmoid bound, which is a real guarantee.")
print(f"    {'mode':<14}{'gate':>6}{'slot norm':>12}")
sig_ok = True
for mode in ("tanh", "sigmoid"):
    for want in (0.0, 0.5, 1.0):
        gate = dc.DrugGate(mode=mode)
        gate.set_strength(want)
        n = gate(cls, drug).norm(dim=1).mean().item()
        print(f"    {mode:<14}{want:>6.2f}{n:>12.3f}")
        if mode == "sigmoid":
            sig_ok &= n <= dc.TARGET_NORM + 1e-3
check("sigmoid never exceeds 13.390", sig_ok)

print("\n=== 7. gradients: the gate moves first, the conditioner follows ===")
print("    The claim is that a closed gate blocks the conditioner for exactly")
print("    one step, then training proceeds. Asserted in the docstring, so")
print("    it gets tested rather than believed.")
torch.manual_seed(0)
conditioner = dc.DrugConditioner(seed=0)
gate = dc.DrugGate(mode="tanh")
x = torch.randn(4, dc.EMBED_DIM + 1)
target = torch.randn(4, dc.EMBED_DIM)

loss = (gate(cls, conditioner(x)) - target).pow(2).mean()
loss.backward()
g_grad = gate.raw.grad.abs().max().item()
c_grad = conditioner.proj.weight.grad.abs().max().item()
check("the gate has a gradient at step 1", g_grad > 0, f"max |grad| = {g_grad:.3e}")
check("the conditioner has NO gradient at step 1", c_grad == 0.0,
      f"max |grad| = {c_grad:.3e}")

with torch.no_grad():
    gate.raw += 0.1                       # one optimiser step on the gate alone
gate.raw.grad = None
conditioner.zero_grad()
loss = (gate(cls, conditioner(x)) - target).pow(2).mean()
loss.backward()
c_grad = conditioner.proj.weight.grad.abs().max().item()
check("the conditioner has a gradient once the gate opens", c_grad > 0,
      f"max |grad| = {c_grad:.3e}")

print("\n=== 8. the per-dimension gate has 512 gates, not 1 ===")
gate = dc.DrugGate(mode="tanh_per_dim")
check("raw is a 512-vector", tuple(gate.raw.shape) == (dc.EMBED_DIM,),
      f"shape {tuple(gate.raw.shape)}")
with torch.no_grad():                      # open half the dimensions only
    gate.raw[: dc.EMBED_DIM // 2] = 2.0
out = gate(cls, drug)
untouched = torch.equal(out[:, dc.EMBED_DIM // 2:], cls[:, dc.EMBED_DIM // 2:])
check("closed dimensions stay at [CLS]", untouched)
check("open dimensions moved", not torch.allclose(out[:, :2], cls[:, :2]))

print("\n=== 9. a bad mode is refused, not silently ignored ===")
try:
    dc.DrugGate(mode="relu")
    check("unknown mode raises", False, "it did not raise")
except ValueError as e:
    check("unknown mode raises ValueError", True, str(e)[:60])

n_pass = sum(ok for _, ok in results)
print("\n" + "=" * 62)
print(f"  {n_pass}/{len(results)} checks passed")
if n_pass != len(results):
    print("  FAILED: " + ", ".join(name for name, ok in results if not ok))
    print("  Do not trust any gated run until these pass.")
print("=" * 62)
sys.exit(0 if n_pass == len(results) else 1)
