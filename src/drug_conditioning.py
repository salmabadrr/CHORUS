"""Turn a compound name + dose into a 512-d vector and substitute it into
EpiAgent's [CLS] slot (position 0).

This follows EpiAgent's own perturbation mechanism, EpiAgent_PT in
EpiAgent/epiagent/model.py lines 745-765:

    pert_global_emb = self.layer_norm_for_GCN(pert_global_emb)   # LayerNorm
    ccre_embeddings = self.cCRE_embedding(input_ids)
    for idx, item in enumerate(input_ids):
        if item[0] != 1:                                         # not [CLS]
            ccre_embeddings[idx, 0, :] = new_emb                 # REPLACE
    ...
    transformer_outputs = self.EpiAgent_transformer(
        ccre_embeddings + rank_embeddings, ...)

Two things we copy from them deliberately:

  * REPLACE position 0, do not add to it. The [CLS] slot is a summary slot,
    not a content slot, so overwriting it costs no cCRE information. Adding
    would leave the model reading a superposition of "summarise this cell"
    and "this drug", which is not something it was pretrained to parse.
  * LayerNorm the vector BEFORE substituting, as the last step. Everything
    the transformer sees at position 0 has been through a LayerNorm, so the
    drug vector has to be too.

Two things we drop:

  * Their GO-graph / SGConv step. A drug has no GO node. Uni-Mol already
    gives us a structural prior over compounds, which is what the GO graph
    was providing for genetic perturbations.
  * Their vocabulary trick. EpiAgent_PT encodes the perturbation as a
    reserved token id at the end of cCRE vocabulary and looks it up in
    cCRE_embedding. We have 289 compounds and a dense 512-d vector per
    compound already, so we feed the vector straight in.

NOTE: rank_embedding is still added at position 0 afterwards, exactly as
upstream does. Position 0 means rank 0, and the drug vector sits in the slot
that carries that rank. We are not changing that.
"""

import os 

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Produced by the RNA side of the project: one row per compound, 512
# Uni-Mol structure dimensions. There is no dose information in it.
UNIMOL_PARQUET = os.path.expanduser(
    "~/thesis-data/scripts/GSE309834_unimol_emb.parquet"
)

EMBED_DIM = 512

# EpiAgent's own cCRE_embedding rows have L2 norm 13.390 +/- 0.437 (measured
# over all 1,355,449 rows of the pretrained checkpoint). That is the scale the
# transformer was pretrained to receive, so it is what we aim the drug vector at.
TARGET_NORM = 13.390 # i computed it from the measure_embedding_norms file, i got the norms, the results is written to: measure_embedding_norms

# Measured over the 287 real compounds in the Uni-Mol parquet
# (logs/drug_embeddings.log): L2 norm 25.03 +/- 0.26. Used only to
# initialise the null-compound vector at the same radius.
UNIMOL_NORM = 25.03

# Doses are stored in cells.csv.gz as strings. UniCure and the Uni-Mol side
# both work in MICROMOLAR, and nothing raises an error if you feed nanomolar
# instead -- it just shifts every dose by ~3 log units in silence. So the
# conversion to uM is explicit and happens before anything else.
DOSE_TO_UM = {
    "10nM": 0.01,
    "100nM": 0.1,
    "1uM": 1.0,
    "10uM": 10.0,
} #doses of our data


# Controls. Every cell in cells.csv.gz carries one of the four dose strings
# above, INCLUDING the controls: there are Vehicle_10nM ... Vehicle_10uM rows.
# For a Vehicle well that label is the solvent volume matching a drug well of
# that concentration, not a concentration of anything active. The amount of
# compound is zero, so the dose feature is zero and the dose string is ignored.
CONTROL_COMPOUNDS = {"Vehicle"}

# No stim is excluded from the study by decision, not handled as a control.
# It is listed here so that a No stim row reaching this module stops the run
# instead of being silently conditioned on something.
EXCLUDED_COMPOUNDS = {"No stim"}


def dose_to_um(dose):
    """'100nM' -> 0.1 (micromolar). Raises on anything unexpected.

    Deliberately strict: a typo or a new dose string should stop the run, not
    quietly become a 0.0 that looks like a valid low dose.
    """
    key = str(dose).strip()
    if key not in DOSE_TO_UM:
        raise KeyError(
            f"unknown dose {dose!r}; expected one of {sorted(DOSE_TO_UM)}"
        )
    return DOSE_TO_UM[key]


def dose_feature(dose, compound=None):
    """'100nM' -> log10(uM + 1), the single scalar appended to the drug vector.

    The +1 keeps the feature positive and finite at every dose we have, and it
    is what makes a dose of zero representable: log10(0 + 1) = 0. This is also
    UniCure's convention, dataloader.py line 150.

    A control compound returns 0.0 whatever its dose string says, because the
    string describes solvent volume rather than drug concentration.
    """
    # if vechile return 0
    if compound is not None and str(compound).strip() in CONTROL_COMPOUNDS:
        return 0.0
    return float(np.log10(dose_to_um(dose) + 1.0))
#if not follow unicure


def load_drug_table(path=UNIMOL_PARQUET):
    """Read the Uni-Mol table into a {compound -> 512-d float32 array} frame.

    Compound names carry TRAILING SPACES in both this parquet and
    cells.csv.gz ('Panobinostat '), so the index is stripped on the way in.
    Read-only: ~/thesis-data is never written to.
    """
    df = pd.read_parquet(path)
    if df.shape[1] != EMBED_DIM:
        raise ValueError(f"expected {EMBED_DIM} columns, got {df.shape[1]}")
    df.index = df.index.astype(str).str.strip()
    if df.index.duplicated().any():
        dupes = df.index[df.index.duplicated()].tolist()
        raise ValueError(f"duplicate compounds after stripping: {dupes}")
    return df.astype(np.float32)


def lookup_drugs(drug_table, compounds, doses, return_control_mask=False):
    """Build the [batch, 513] input to DrugConditioner.

    compounds: list of compound names (stripped or not, we strip)
    doses:     list of dose strings, same length

    Returns a float32 tensor, or (tensor, control_mask) when asked. Missing
    compounds raise -- a drug we cannot look up must not silently become a
    zero vector, because a zero vector is a perfectly valid-looking input
    that means nothing.

    CONTROLS. A control has no Uni-Mol row, so its 512 compound slots are
    filled with zeros HERE and overwritten by DrugConditioner's learnable
    null-compound vector in forward(). The zeros never reach the Linear.
    Pass return_control_mask=True to get the boolean mask that tells the
    conditioner which rows to overwrite; without it, a control raises, so
    old call sites cannot silently feed zeros into the model.
    """
    if len(compounds) != len(doses):
        raise ValueError("compounds and doses must be the same length")

    rows = []
    is_control = []
    for compound, dose in zip(compounds, doses):
        name = str(compound).strip()

        if name in EXCLUDED_COMPOUNDS:
            raise KeyError(
                f"{name!r} is excluded from the study and must be filtered out "
                "before this point, not conditioned on"
            )

        if name in CONTROL_COMPOUNDS:
            if not return_control_mask:
                raise KeyError(
                    f"{name!r} is a control and needs the null-compound vector; "
                    "call lookup_drugs(..., return_control_mask=True) and pass "
                    "the mask to DrugConditioner.forward"
                )
            vec = np.zeros(EMBED_DIM, dtype=np.float32)
            is_control.append(True)
        else:
            if name not in drug_table.index:
                raise KeyError(f"compound {name!r} is not in the Uni-Mol table")
            vec = drug_table.loc[name].to_numpy(dtype=np.float32)
            is_control.append(False)

        rows.append(np.concatenate([vec, [dose_feature(dose, name)]]))

    out = torch.from_numpy(np.stack(rows).astype(np.float32))
    if return_control_mask:
        return out, torch.tensor(is_control, dtype=torch.bool)
    return out


class DrugConditioner(nn.Module):
    """[batch, 513] -> [batch, 512] at EpiAgent's own embedding scale.

    513 = 512 Uni-Mol dimensions + 1 dose feature.

    WHY THE LAYERNORM GAIN IS NOT 1.0
    ---------------------------------
    Uni-Mol vectors have L2 norm 25.03 +/- 0.26. EpiAgent's cCRE_embedding
    rows have norm 13.390 +/- 0.437. Same 512 dimensions, two different
    spaces, and Uni-Mol is 1.87x too long.

    A default nn.LayerNorm(512) does NOT fix this. LayerNorm centres each
    vector and scales it to unit variance per dimension, which puts its norm
    at sqrt(512) = 22.63 -- still 1.69x too big. EpiAgent_PT gets away with a
    default-looking LayerNorm only because its gain was LEARNED during
    pretraining; ours starts from scratch.

    So the gain is initialised to TARGET_NORM / sqrt(512) = 0.5918, which puts
    the output norm at 13.39 from step zero. It stays learnable, so training
    can move it.
    """

    def __init__(self, in_dim=EMBED_DIM + 1, out_dim=EMBED_DIM,
                 target_norm=TARGET_NORM, seed=0):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

        # The scale fix. Uniform gain c on a LayerNorm output gives norm
        # c * sqrt(out_dim), so c = target / sqrt(out_dim) hits the target.
        with torch.no_grad():
            self.norm.weight.fill_(target_norm / (out_dim ** 0.5))
            self.norm.bias.zero_()

        # THE NULL COMPOUND. Vehicle cells have no Uni-Mol row, so they get
        # this one learned vector instead, shared by every control cell.
        #
        # Why learned and not zeros: zeros is a real point in the space, and
        # the Linear cannot tell "no drug" from "a drug that happens to sit
        # at the origin". A parameter lets the model place "no drug" wherever
        # it needs to be, and the gradient that trains it comes from the
        # control cells themselves.
        #
        # Initialised at Uni-Mol's own radius, 25.03, so it starts
        # in-distribution with the real compound rows the Linear also sees.
        gen = torch.Generator().manual_seed(seed)
        null = torch.randn(out_dim, generator=gen)
        self.null_compound = nn.Parameter(null * (UNIMOL_NORM / null.norm()))

    def forward(self, drug_input, is_control=None):
        """drug_input: [batch, 513]. is_control: [batch] bool, or None.

        Rows flagged as control have their 512 compound slots replaced by the
        learnable null vector. Their dose slot is already 0 from dose_feature.
        """
        if is_control is not None and bool(is_control.any()):
            mask = is_control.to(drug_input.device)
            drug_input = drug_input.clone()
            drug_input[mask, :EMBED_DIM] = self.null_compound.to(drug_input.dtype)
            drug_input[mask, EMBED_DIM] = 0.0

        # LayerNorm LAST, so it is the final word on the scale. Putting it
        # before the Linear would let the Linear undo it.
        return self.norm(self.proj(drug_input))


class DrugGate(nn.Module):
    """How much of the drug vector actually reaches position 0.

    WHY THIS EXISTS
    ---------------
    Substituting an untrained vector into [CLS] measurably damages the model:
    -0.0161 correlation across 208 held-out conditions, worse in 92% of them
    (results/predict_treated.csv, 29 Dec). The drug vector is not neutral at
    initialisation, it is harmful, so training starts in a hole and the first
    thing it has to do is climb back out.

    A gate that starts CLOSED removes the hole. At initialisation the slot
    holds EpiAgent's own [CLS] and nothing else, so the conditioned model is
    identical to the unconditioned one and the floor is exactly 0.00 rather
    than -0.0161. Training opens the gate only if the drug earns it.

    This is Flamingo's trick: gated cross-attention with a tanh gate whose
    scalar starts at 0, so the frozen language model is untouched at step 0
    (arXiv 2204.14198). ControlNet's zero convolutions and LoRA's zero-
    initialised B matrix are the same idea.

    THE GATE DOES NOT REPLACE THE CONDITIONER. It scales its output. The
    Linear still has to learn the Uni-Mol -> EpiAgent mapping; the gate only
    decides how loudly it speaks.

    MODES
    -----
    replace       what we did before: slot := drug. No gate, kept so old
                  results stay reproducible.
    tanh          slot := cls + tanh(g) * drug,  g starts at 0.
                  Flamingo's form. Unbounded in principle, bounded in
                  practice by tanh saturating at 1.
    linear        slot := cls + g * drug,  g starts at 0.
                  No squashing. Cleanest gradient, nothing stops it growing.
    sigmoid       slot := (1-a) * cls + a * drug,  a = sigmoid(g), g = -6
                  so a starts at 0.0025. An INTERPOLATION, not an addition.
    tanh_per_dim  slot := cls + tanh(g) * drug with g a 512-vector of zeros.
                  Lets the model route the drug into some dimensions of the
                  summary and leave others alone.

    WHY SIGMOID IS NOT JUST TANH WITH DIFFERENT ARITHMETIC
    ------------------------------------------------------
    The additive modes change the NORM of the slot. [CLS] and the drug vector
    are both at 13.39, so at full strength their sum can reach 26.8, which is
    twice what the transformer was pretrained to receive at any position. The
    scale fix in DrugConditioner exists precisely to avoid that, and additive
    gating quietly reintroduces it as the gate opens.

    The sigmoid mode is a convex combination, so the result can never be
    longer than 13.39. It trades expressiveness for staying in distribution.
    Which matters more is an empirical question, which is why both are here.

    GRADIENTS AT A CLOSED GATE
    --------------------------
    dL/dg          = dL/dslot . drug        nonzero, the gate moves at step 1
    dL/dconditioner = dL/dslot . tanh(g) = 0  zero at step 1 ONLY

    So the conditioner is unreachable for exactly one step and trains normally
    after. Same self-starting behaviour as ControlNet. Warm-starting the
    conditioner makes that first step more useful.
    """

    MODES = ("replace", "tanh", "linear", "sigmoid", "tanh_per_dim")

    def __init__(self, mode="tanh", dim=EMBED_DIM):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown gate mode {mode!r}; expected one of {self.MODES}")
        self.mode = mode

        if mode == "replace":
            self.raw = None
        elif mode == "sigmoid":
            # sigmoid(-6) = 0.0025, as close to shut as makes no difference
            # while keeping a usable gradient.
            self.raw = nn.Parameter(torch.full((1,), -6.0))
        elif mode == "tanh_per_dim":
            self.raw = nn.Parameter(torch.zeros(dim))
        else:
            self.raw = nn.Parameter(torch.zeros(1))

    def strength(self):
        """The effective gate, for logging. A scalar, or the mean per-dim gate."""
        if self.mode == "replace":
            return 1.0
        with torch.no_grad():
            if self.mode == "linear":
                g = self.raw
            elif self.mode == "sigmoid":
                g = torch.sigmoid(self.raw)
            else:
                g = torch.tanh(self.raw)
            return float(g.mean())

    def set_strength(self, value):
        """Force the effective gate to `value`, for sweeping it without training.

        Inverts whichever activation this mode uses, so a sweep over `value`
        means the same thing in every mode and the curves are comparable.
        """
        if self.mode == "replace":
            if value != 1.0:
                raise ValueError("the replace mode has no gate to set")
            return
        v = float(value)
        with torch.no_grad():
            if self.mode == "linear":
                raw = v
            elif self.mode == "sigmoid":
                v = min(max(v, 1e-6), 1 - 1e-6)
                raw = float(np.log(v / (1.0 - v)))
            else:
                v = min(max(v, -1 + 1e-6), 1 - 1e-6)
                raw = float(np.arctanh(v))
            self.raw.fill_(raw)

    def forward(self, cls_slot, drug_vec):
        """cls_slot, drug_vec: [batch, 512]. Returns the new position 0."""
        drug_vec = drug_vec.to(cls_slot.dtype)

        if self.mode == "replace":
            return drug_vec

        raw = self.raw.to(cls_slot.dtype)
        if self.mode == "sigmoid":
            a = torch.sigmoid(raw)
            return (1.0 - a) * cls_slot + a * drug_vec
        if self.mode == "linear":
            return cls_slot + raw * drug_vec
        return cls_slot + torch.tanh(raw) * drug_vec


def forward_with_drug(model, input_ids, drug_vec, return_transformer_output=True,
                      gate=None):
    """Run EpiAgent with `drug_vec` substituted into position 0.

    model:     a frozen EpiAgent (from scripts/zeroshot_embed.py build_model)
    input_ids: [batch, seq] int64, already [CLS] + cCREs + [SEP] + padding
    drug_vec:  [batch, 512] from DrugConditioner, or None for plain [CLS]

    Returns the transformer output, same shape as model(...)['transformer_outputs'].

    This duplicates four lines of EpiAgent.forward rather than subclassing it,
    because the point is to make the one changed line obvious. EpiAgent/ is an
    upstream clone and is not modified.
    """
    ccre_embeddings = model.cCRE_embedding(input_ids)

    if drug_vec is not None:
        if drug_vec.shape[0] != input_ids.shape[0]:
            raise ValueError(
                f"drug_vec batch {drug_vec.shape[0]} != input batch {input_ids.shape[0]}"
            )
        # THE ONE CHANGED LINE. Replace, do not add. Cast because the
        # conditioner runs in fp32 while the model runs in fp16.
        #
        # With a gate, the slot is a mix of EpiAgent's own [CLS] and the drug
        # instead, and a gate at its initial value leaves [CLS] untouched.
        # See DrugGate.
        ccre_embeddings = ccre_embeddings.clone()
        if gate is None:
            ccre_embeddings[:, 0, :] = drug_vec.to(ccre_embeddings.dtype)
        else:
            ccre_embeddings[:, 0, :] = gate(ccre_embeddings[:, 0, :].clone(), drug_vec)

    rank_indices = (torch.arange(input_ids.shape[1], device=input_ids.device)
                    .unsqueeze(0).expand_as(input_ids))
    rank_embeddings = model.rank_embedding(rank_indices)

    # key_padding_mask=(input_ids != 0) is upstream's convention, inverted
    # relative to stock PyTorch. Copied verbatim so padding is handled the
    # same way it was during pretraining.
    return model.EpiAgent_transformer(
        ccre_embeddings + rank_embeddings,
        key_padding_mask=(input_ids != 0),
    )
