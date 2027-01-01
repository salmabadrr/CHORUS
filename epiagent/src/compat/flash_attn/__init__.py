"""
A stand-in for the real flash-attn package.

Why this exists
---------------
EpiAgent does `from flash_attn.models.bert import BertEncoder` at the top of
epiagent/model.py. The real flash-attn cannot be used on our GPU:

  * our card is a Quadro RTX (Turing, compute capability 7.5)
  * FlashAttention 2 supports Ampere (8.0) and newer only; its setup.py has the
    line `cc_flag.append("arch=compute_75,code=sm_75")` commented out, so Turing
    is deliberately not built
  * flash_attn/__init__.py does an unguarded `import flash_attn_2_cuda`, so the
    package cannot even be imported without those compiled kernels

So we provide our own package of the same name. Put this directory's PARENT on
sys.path before importing epiagent and this is what gets imported.

The real package is not needed: the attention maths is ordinary, and PyTorch's
scaled_dot_product_attention gives us a memory-efficient kernel that does run on
Turing. See models/bert.py for the implementation.

NOTE: deliberately empty. Do not import CUDA kernels here.
"""
