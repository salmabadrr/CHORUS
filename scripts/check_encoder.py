"""Step 2 of the plan: does our replacement encoder match the real weights?

Run it from the top of the repo:

    python scripts/check_encoder.py
    python scripts/check_encoder.py /path/to/pretrained_EpiAgent.pth

What it does, in order:

  1. puts src/compat on the import path, so `import flash_attn` finds OUR
     version instead of the real package (which cannot even be imported on a
     Turing GPU -- that is the whole reason this file exists)
  2. checks that the import actually worked
  3. finds the checkpoint
  4. compares every parameter name and shape in our BertEncoder against the
     EpiAgent_transformer.* tensors in the checkpoint

WHAT YOU WANT TO SEE
    PERFECT MATCH - the weights will load with strict=True

Anything else means the replacement encoder is wrong and must be fixed before
any training or inference. Send me the whole output either way.

It loads the checkpoint on the CPU and never moves it to the GPU, so it needs
about 6 GB of RAM for a moment and no GPU at all. It is safe to run while
something else is using the card.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# Where the checkpoint might be, in the order we look.
CANDIDATES = [
    "pretrained_EpiAgent.pth",
    os.path.join(REPO, "pretrained_EpiAgent.pth"),
    os.path.join(REPO, "weights", "pretrained_EpiAgent.pth"),
    os.path.expanduser("~/Salma/pretrained_EpiAgent.pth"),
    os.path.expanduser("~/pretrained_EpiAgent.pth"),
]


def fail(message):
    print(f"\nSTOPPED: {message}")
    sys.exit(1)


def find_checkpoint(argv):
    if len(argv) > 1:
        path = argv[1]
        if not os.path.isfile(path):
            fail(f"no file at {path}")
        return path
    for path in CANDIDATES:
        if os.path.isfile(path):
            return path
    fail(
        "could not find pretrained_EpiAgent.pth. Looked in:\n  "
        + "\n  ".join(CANDIDATES)
        + "\nPass the path yourself:  python scripts/check_encoder.py <path>"
    )


def main():
    print("=" * 62)
    print("STEP 2 - checking the encoder against the pretrained weights")
    print("=" * 62)

    # 1. our flash_attn must shadow the real one
    compat = os.path.join(REPO, "src", "compat")
    if not os.path.isdir(compat):
        fail(f"{compat} is missing - unpack chorus-to-hpc.zip in the repo root")
    sys.path.insert(0, compat)

    # 2. confirm the import resolves to OUR copy, not a real installed package
    try:
        import flash_attn
    except Exception as exc:                      # noqa: BLE001
        fail(f"could not import flash_attn at all: {exc!r}")

    where = getattr(flash_attn, "__file__", "?")
    print(f"\nimport flash_attn  ->  {where}")
    if compat not in os.path.abspath(where or ""):
        fail(
            "that is the REAL flash_attn, not our replacement. The real one "
            "needs CUDA kernels this GPU cannot build. Run from the repo root, "
            "or uninstall it:  pip uninstall flash-attn"
        )
    print("                       (our replacement - correct)")

    try:
        import torch                              # noqa: F401
    except Exception as exc:                      # noqa: BLE001
        fail(f"PyTorch is not importable: {exc!r}")
    try:
        import transformers                       # noqa: F401
    except Exception as exc:                      # noqa: BLE001
        fail(
            f"the transformers package is needed for BertConfig: {exc!r}\n"
            "         fix with:  pip install transformers"
        )

    # 3. the checkpoint
    checkpoint = find_checkpoint(sys.argv)
    size_gib = os.path.getsize(checkpoint) / 1024**3
    print(f"checkpoint         ->  {checkpoint}  ({size_gib:.2f} GiB)")
    if size_gib < 5.0:
        print("  WARNING: expected about 5.40 GiB. A smaller file usually means")
        print("           the download was cut short, or gdown saved an HTML")
        print("           error page instead of the file.")

    # 4. the comparison itself
    print("\nloading (about 6 GB of RAM, takes a minute on a spinning disk)...")
    from flash_attn.models.bert import check_against_checkpoint

    ok = check_against_checkpoint(checkpoint)

    print("\n" + "=" * 62)
    if ok:
        print("RESULT: PASS. The encoder is correct; Step 3 is next.")
    else:
        print("RESULT: FAIL. Do not go further - send me the output above.")
    print("=" * 62)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
