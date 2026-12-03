# Symmetry annotation

How the symmetry sets used by `evaluation/evaluator.py` are obtained, why the shipped ones are
incomplete, and what this repository changes. Every number below is a measurement on the
evaluation meshes, reproducible with `evaluation/detect_symmetry.py --criterion bop`. The setting of
the paper is **`SYM_MODE=hausdorff`** (§2), the default; it is the revised annotation of Tab. 10 of
the paper, and Tab. 1 of the paper is scored under it. Tab. 11 of the paper scores the
same runs under the original annotation (`SYM_MODE=bop`).

Symmetry matters because it enters the metric twice: MSSD and MSPD minimise over the symmetry set
(so BOP AR depends on it), and `ADD(S)-0.1d` uses ADD-S instead of ADD for objects that carry one.
An object that is symmetric but not annotated is therefore scored as if a pose that is correct up
to its own symmetry were wrong.

## 1. What the shipped annotation is

Four hand-made sources, unioned. §8 splits the census table by which of them wrote each entry.

| source | covers | what it provides |
|---|---|---|
| BOP `models_info.json` | YCB-V, LINEMOD, TOYL | `symmetries_discrete` / `symmetries_continuous` per object. The shipped files are byte-identical to the official BOP release — md5 `f40c25e0…` (ycbv), `9f88a311…` (lm), `14303a11…` (tyol) for `models_eval/models_info.json`, and the three copies BOP ships (`models`, `models_eval`, `models_fine`) agree |
| BOP `symmetric_obj_ids` (`bop_toolkit/dataset_params.py`) | YCB-V, LINEMOD, TOYL | a LIST of objects BOP evaluates with ADI instead of ADD — no transformations, see §6 |
| FoundationPose overrides (`evaluator.apply_ycbv_symmetry_overrides`) | YCB-V only | replaces the BOP entry for cylinders 1/4/6/18 and bowl 13 with a continuous Z axis, and for boxes 2/3/9/21 with 8 discrete matrices |
| Oryon (`oryon/scripts/data/nocs_bop_models.py`) | NOCS / Real275 | the entire file. Real275 is not a BOP dataset, so there is no BOP row to override; Oryon writes `models_info.json` itself and assigns a continuous Z axis by a substring match on the file name |

They disagree with each other and with the meshes, in both directions — objects that are
symmetric and unannotated, and objects that are annotated and not symmetric.

## 2. The criterion

A candidate rotation `S` is accepted exactly as BOP accepts one — BOP Challenge 2020, §2.3:

> a set of candidate symmetry transformations is defined as `S'_M = {S : h(V_M, S·V_M) < ε}`,
> where `h` is the Hausdorff distance calculated between the vertices `V_M` of the object model
> `M` in the canonical and the transformed pose. The allowed deviation is bounded by
> `ε = max(15 mm, 0.1 d)`, where `d` is the diameter … Secondly, the final set of symmetry
> transformations `S_M` is defined as a subset of `S'_M` which consists of those symmetry
> transformations that **cannot be resolved by the model texture (decided subjectively by the
> organizers of the challenge)**.

**Step 1 is reproduced; step 2 is not.** It has no numeric form, so what this annotation holds is
`S'_M`, and §9 lists the objects that survive step 1 and should not have. The rule is BOP's own, not a
threshold of ours.

| step | rule | why |
|---|---|---|
| axis | direction **and through-point** are fitted, then refined | a mug's axis is degrees off model Z and its centroid is not on it, so testing about model Z alone reports a symmetric object as asymmetric. The axes are fitted on a mean residual, because BOP publishes how a candidate is TESTED, not how one is proposed |
| n-fold | `n = 2..6`; **every** rotation `2πk/n`, `k = 1..n-1`, must pass | testing only the generator made TOYL 15 come out "5-fold" while 3- and 6-fold failed, which no cyclic group allows |
| closure | `n` is accepted only if every divisor of `n` also passes | a cyclic group of order `n` contains one of order `m` for every `m` dividing `n` |
| group | secondary axes promote `C_n` to `D_n`, and **every element of the group** is scored, not just the generators | two perpendicular half-turns generate a third that nobody fitted, and that is where a shape that is not really symmetric breaks (§9) |
| continuous | all of `n = 2..6` pass | a body of revolution is flat in `n`; a merely round object degrades as `n` grows |

### Union, not replacement

For YCB-V, LINEMOD and TOYL the measured symmetries are **added** to whatever the shipped sources
declare; nothing is removed, so published numbers stay comparable. NOCS is the exception (§4): its
declared axis is geometrically wrong, so there the annotation is corrected rather than extended.

## 3. What the annotation changes

`HAUS_CONTINUOUS` (24 objects), `HAUS_DISCRETE` (23) and `HAUS_REMOVED` (2) in
`evaluation/evaluator.py`. Groups are named as §9 names them.

| dataset | added where nothing was declared | made more specific |
|---|---|---|
| **YCB-V** (→ HO3D, YCBInEOAT) | 5 mustard bottle `C2`; 7 pudding box `D4`; 8 gelatin box `D4`; 12 bleach cleanser `C2`; 17 scissors `C2` | 2, 3, 9 `discrete ×8` → `D2`; 21 foam brick `discrete ×8` → `D4`; 16 wood block `discrete ×7` → `SO(2)`; 19, 20 clamps `discrete ×1` → `C2` |
| **LINEMOD** | 12 holepuncher `C2` | 10 eggbox, 11 glue `discrete ×1` → `C2` |
| **TOYL** | 8 plastic bottle, 17 can, 18 can `SO(2)`; 1 remote, 2 magazine, 14 cracker box `D2`; 9 croc `C2` | 15 milk carton `discrete ×1` → `D6`; 16 plastic container `discrete ×1` → `D2`; 19 basket `discrete ×1` → `C2` |
| **NOCS** | — (replaced, §4) | — |

Four of these are step-1 false positives and are flagged as such in §9: YCB-V 7 and 8 reach `D4`
only because `ε` floors at 15 mm, TOYL 15 reaches `D6` because `ε` is 26 mm on a 262 mm carton,
TOYL 9 `croc` and YCB-V 16 `wood block` should carry nothing and `D4` respectively. They are in the
tables as measured, because removing them by hand is step 2.

## 4. NOCS — corrected, not extended

Two independent defects in the shipped NOCS annotation, both traced to its generation:

**(a) The rotation axis is hardcoded.** Every `symmetries_continuous` entry is
`axis = (0,0,1), offset = (0,0,0)`, but the NOCS meshes are **y-up**. Measured `err` about the
declared axis is an order of magnitude outside tolerance; about the fitted axis — which converges
to `(0, ±1, 0)` for all nine bottle/bowl/can models — every one of them passes.
The declared symmetry is therefore applied about an axis the object is not symmetric about, so the
minimisation inside MSSD/MSPD forgives rotations in the wrong direction and does not exploit the
real symmetry.

**(b) `'can'` matches `'canon'`.** The generator selected the NOCS-convention categories
{bottle, bowl, can} by substring, and `can` is a substring of `canon`, so the two Canon cameras
were annotated as bodies of revolution. The decisive evidence is which cameras carry the
declaration:

| object | `'can'` in name | declared | measured `h` | `ε` |
|---|---|---|---|---|
| `camera_canon_len_norm` | yes | yes | **27.0 mm** | 18.2 |
| `camera_canon_wo_len_norm` | yes | yes | **23.9 mm** | 15.8 |
| `camera_shengjun_norm` | no | no | 15.9 mm | 15.0 |

All three cameras fail by a similar margin and none is symmetric; only the two whose names contain
`can` were declared. The axis the optimiser finds for
them differs completely between the two models (`(-0.99, 0.08, 0.11)` vs `(0.03, -0.02, 1)`),
which is what one expects when no symmetry axis exists.

### NOCS changes

| item | shipped | here |
|---|---|---|
| axis of every continuous entry | `(0,0,1)` | fitted, `(0, ±1, 0)` |
| continuous objects | 11 | **9**: the three bottles, the three bowls, `can_arizona_tea`, `can_green`, `can_lotte_milk` |
| `camera_canon_len_norm` | continuous | **removed** — `h` 27.0 mm against `ε` 18.2 |
| `camera_canon_wo_len_norm` | continuous | **removed** — `h` 23.9 mm against `ε` 15.8 |
| `camera_shengjun_norm` | — | unchanged, none |
| `laptop_air_xin_norm`, `laptop_alienware_norm` | — | **added**, `C2` |

So NOCS loses the two substring false positives, gains two laptop lids, and has nine axes
corrected — the opposite pattern to YCB-V and TOYL, which only gain.

The two laptops are the clearest case of §2's missing step 2 in this dataset: they pass only
because `ε = 0.1 d` reaches 40 mm on a 400 mm object (§9).

## 5. Reproducing

The revised annotation lives in `evaluation/evaluator.py` as `apply_hausdorff_symmetry_overrides()`
and the `HAUS_*` tables — every entry carries its measured `h` and that object's `ε` in a comment.

```bash
# measure every object under this rule and print the evaluator tables
python evaluation/detect_symmetry.py --datasets ycbv lm toyl nocs --criterion bop --emit
#   --max-order N  highest n tested (default 6)

# score under the revised annotation (Tab. 1 of the paper); both variables are the defaults
SYM_MODE=hausdorff ADI_FROM_BOP=0 python ...
```

`SYM_MODE` takes `hausdorff` (**the default**) or `bop` (the shipped annotation untouched, for
reproducing published numbers; Tab. 11 of the paper). `ADI_FROM_BOP` defaults to `0`, the branch of §6; set it to `1` for
BOP's own `symmetric_obj_ids`. Both defaults are the setting of the paper, so the commands above
spell them out only to be explicit. `--emit` refuses to print a table whose entries do
not re-score within tolerance from the model mesh, which is what catches a unit slip between the
fit frame and model millimetres (§9).

## 6. Which list `ADD(S)` branches on

The two BOP sources of §1 are not interchangeable, and BOP defines `ADD(S)-0.1d` on the second.
The toolkit says so where it declares the list:

```python
# ID's of objects with ambiguous views evaluated using the ADI pose error
# function (the others are evaluated using ADD).
symmetric_obj_ids = {...}
```

`models_info` answers a different question — does an exact transformation exist — and MSSD/MSPD
need that, because they minimise over transformations. A mug with a handle is view-ambiguous
whenever the handle is hidden, so BOP evaluates it with ADI, but it admits no exact rotation and
therefore carries nothing in `models_info`; ADD-S's nearest-neighbour matching is what absorbs
the ambiguity, which is exactly why the ADI list exists separately.

Branching `ADD(S)` on whether `models_info` carries a transform scores the
view-ambiguous-but-not-symmetric objects with plain ADD:

| dataset | `symmetric_obj_ids` | carried a transform | scored with ADD instead of ADI |
|---|--:|--:|---|
| TOYL | 16 | 8 | 3, 4, 5, 6, 8, 17, 18, 21 |
| LINEMOD | 4 | 3 | 7 (cup) |
| YCB-V | 8 | 7 | 14 (mug) |

### What this repository does

**`ADD(S)-0.1d` uses ADD-S exactly where the object carries an annotated rotation axis, and ADD
otherwise.** That is `ADI_FROM_BOP=0`, and it is a deliberate departure from the paragraph above:
BOP documents `symmetric_obj_ids` as the list ADI branches on, and this does not use it.

The reason is consistency. `symmetric_obj_ids` exists only for datasets BOP defines, so with
`ADI_FROM_BOP=1` three of the six datasets (YCB-V, LINEMOD, TOYL) branch on the index while the
other three (Real275, HO3D, YCBInEOAT) have no list and already branch on the annotation. One
table was being scored under two conventions. Branching on the annotation everywhere removes that,
at the cost of departing from BOP's definition.

What it costs is on the record. Twenty-two objects change branch, and they cut both ways: fifteen
boxes and cans gain ADD-S because they gained an axis, and **seven handled vessels lose it** —
YCB-V 14 `mug`, LINEMOD 7 `cup`, TOYL 3, 4, 5, 6, 21 — which are precisely the objects BOP put on
the list and which have no exact transformation to declare. Tab. 1 of the paper against Tab. 11 of the
paper shows the effect on every method.

`ADI_FROM_BOP=1` restores BOP's own branch.

## 7. Scope and limits

* **Step 2 is missing.** BOP keeps only the transformations "that cannot be resolved by the model
  texture", decided subjectively by the organisers (§2). That has no numeric form, so this
  annotation is step 1 alone and carries its false positives: YCB-V 16 `wood block` declared a body
  of revolution where BOP itself ships `D4`, YCB-V 7 and 8 declared `D4` off the 15 mm floor,
  TOYL 15 declared `D6`, TOYL 9 `croc` and two NOCS laptop lids declared `C2` because `ε = 0.1 d`
  grows with the model. §9 lists them; none is removed by hand.
* `ε = max(15 mm, 0.1 d)` is BOP's, not tuned here and not tuned per dataset.
* Candidate axes are proposed by a fit on a mean residual and only *tested* by BOP's rule. BOP
  publishes the test, not the proposal, so there is no published procedure to follow here.
* Reflections are not considered: BOP poses are proper rotations.
* Discrete orders above 6 are not tested by default.
* `ADD(S)-0.1d` branches on the annotation rather than on `symmetric_obj_ids`, which is a
  departure from BOP's documented use of that list; §6 records it.
* The measurement uses the evaluation meshes (`models_eval` for YCB-V/LINEMOD, `models_bop` for
  TOYL, `obj_models/real_test` for NOCS), i.e. the same geometry the metric scores against.

## 8. Census — every object

All 75 objects of the four evaluation sets under the rule of §2, from
`evaluation/detect_symmetry.py --criterion bop`. The two declaration columns are what the
shipped sources say, written the way they write it (`continuous` = a `symmetries_continuous`
entry, `discrete ×N` = `N` matrices listed under `symmetries_discrete`; **`N` counts matrices,
not distinct rotations** — the FoundationPose `# Rectangle box` override lists eight and they
collapse to four). `measured` is the group the object actually carries, §9. `h` is the worst
Hausdorff displacement over that group where one was accepted, and the best half-turn's
otherwise, against that object's `ε = max(15 mm, 0.1 d)`. `BOP idx` is membership of
`dataset_params.symmetric_obj_ids`, the list BOP's `ADD(S)` branches on (§6); NOCS is not a BOP
dataset, so it does not apply there.

### YCB-V

| obj | name | BOP idx | models_info (BOP) | override | **measured** | `h` | `ε` |
|---|---|---|---|---|---|---|---|
| 1 | master chef can | ✓ | discrete ×1 | continuous + discrete ×1 (FP) | `SO(2)` | 4.5 mm | 17.2 mm |
| 2 | cracker box | ✗ | — | discrete ×8 (FP) | `D2 (Klein)`, order 4 | 7.2 mm | 27.0 mm |
| 3 | sugar box | ✗ | — | discrete ×8 (FP) | `D2 (Klein)`, order 4 | 5.2 mm | 19.8 mm |
| 4 | tomato soup can | ✗ | — | continuous + discrete ×1 (FP) | `SO(2)` | 5.8 mm | 15.0 mm |
| 5 | mustard bottle | ✗ | — | — | `C2`, order 2 | 3.6 mm | 19.6 mm |
| 6 | tuna can | ✗ | — | continuous + discrete ×1 (FP) | `SO(2)` | 5.4 mm | 15.0 mm |
| 7 | pudding box | ✗ | — | — | `D4`, order 8 | 14.1 mm | 15.0 mm |
| 8 | gelatin box | ✗ | — | — | `D4`, order 8 | 9.9 mm | 15.0 mm |
| 9 | potted meat can | ✗ | — | discrete ×8 (FP) | `D2 (Klein)`, order 4 | 6.2 mm | 15.0 mm |
| 10 | banana | ✗ | — | — | — | 21.4 mm | 19.8 mm |
| 11 | pitcher base | ✗ | — | — | — | 30.1 mm | 26.0 mm |
| 12 | bleach cleanser | ✗ | — | — | `C2`, order 2 | 16.2 mm | 26.0 mm |
| 13 | bowl | ✓ | continuous | — | `SO(2)` | 3.4 mm | 16.2 mm |
| 14 | mug | ✓ | — | — | — | 28.6 mm | 15.0 mm |
| 15 | power drill | ✗ | — | — | — | 35.5 mm | 22.6 mm |
| 16 | wood block | ✓ | discrete ×7 | — | `SO(2)` | 16.8 mm | 23.7 mm |
| 17 | scissors | ✗ | — | — | `C2`, order 2 | 12.5 mm | 20.4 mm |
| 18 | large marker | ✓ | continuous | continuous + discrete ×1 (FP) | `SO(2)` | 3.8 mm | 15.0 mm |
| 19 | large clamp | ✓ | discrete ×1 | — | `C2`, order 2 | 6.6 mm | 17.5 mm |
| 20 | xl clamp | ✓ | discrete ×1 | — | `C2`, order 2 | 6.9 mm | 21.7 mm |
| 21 | foam brick | ✓ | discrete ×1 | discrete ×8 (FP) | `D4`, order 8 | 13.6 mm | 15.0 mm |

### LINEMOD

| obj | name | BOP idx | models_info (BOP) | override | **measured** | `h` | `ε` |
|---|---|---|---|---|---|---|---|
| 1 | ape | ✗ | — | — | — | 20.2 mm | 15.0 mm |
| 2 | benchvise | ✗ | — | — | — | 38.7 mm | 24.8 mm |
| 3 | bowl | ✓ | continuous | — | `SO(2)` | 4.3 mm | 16.7 mm |
| 4 | camera | ✗ | — | — | — | 21.5 mm | 17.2 mm |
| 5 | can | ✗ | — | — | — | 26.7 mm | 20.1 mm |
| 6 | cat | ✗ | — | — | — | 26.9 mm | 15.5 mm |
| 7 | cup | ✓ | — | — | — | 23.6 mm | 15.0 mm |
| 8 | driller | ✗ | — | — | — | 48.4 mm | 26.1 mm |
| 9 | duck | ✗ | — | — | — | 15.9 mm | 15.0 mm |
| 10 | eggbox | ✓ | discrete ×1 | — | `C2`, order 2 | 11.3 mm | 16.5 mm |
| 11 | glue | ✓ | discrete ×1 | — | `C2`, order 2 | 9.2 mm | 17.6 mm |
| 12 | holepuncher | ✗ | — | — | `C2`, order 2 | 13.3 mm | 15.0 mm |
| 13 | iron | ✗ | — | — | — | 45.1 mm | 27.8 mm |
| 14 | lamp | ✗ | — | — | — | 56.2 mm | 28.3 mm |
| 15 | phone | ✗ | — | — | — | 33.7 mm | 21.2 mm |

### TOYL

| obj | name | BOP idx | models_info (BOP) | override | **measured** | `h` | `ε` |
|---|---|---|---|---|---|---|---|
| 1 | remote | ✗ | — | — | `D2 (Klein)`, order 4 | 11.6 mm | 15.2 mm |
| 2 | magazine | ✗ | — | — | `D2 (Klein)`, order 4 | 12.0 mm | 21.9 mm |
| 3 | mug | ✓ | — | — | — | 20.1 mm | 15.0 mm |
| 4 | mug | ✓ | — | — | — | 21.7 mm | 15.0 mm |
| 5 | mug | ✓ | — | — | — | 33.5 mm | 18.4 mm |
| 6 | mug | ✓ | — | — | — | 33.2 mm | 17.7 mm |
| 7 | mug | ✓ | continuous | — | `SO(2)` | 4.2 mm | 15.4 mm |
| 8 | plastic bottle | ✓ | — | — | `SO(2)` | 5.2 mm | 24.3 mm |
| 9 | croc | ✗ | — | — | `C2`, order 2 | 26.5 mm | 30.4 mm |
| 10 | cup | ✓ | continuous | — | `SO(2)` | 2.8 mm | 18.4 mm |
| 11 | cup | ✓ | continuous | — | `SO(2)` | 3.1 mm | 17.1 mm |
| 12 | plate | ✓ | continuous | — | `SO(2)` | 2.4 mm | 18.5 mm |
| 13 | plate | ✓ | continuous | — | `SO(2)` | 2.7 mm | 18.7 mm |
| 14 | cracker box | ✗ | — | — | `D2 (Klein)`, order 4 | 4.4 mm | 27.5 mm |
| 15 | milk carton | ✓ | discrete ×1 | — | `D6`, order 12 | 25.9 mm | 26.3 mm |
| 16 | plastic container | ✓ | discrete ×1 | — | `D2 (Klein)`, order 4 | 11.0 mm | 21.3 mm |
| 17 | can | ✓ | — | — | `SO(2)` | 5.0 mm | 15.0 mm |
| 18 | can | ✓ | — | — | `SO(2)` | 2.6 mm | 15.0 mm |
| 19 | basket | ✓ | discrete ×1 | — | `C2`, order 2 | 9.6 mm | 33.8 mm |
| 20 | mug | ✗ | — | — | — | 28.1 mm | 16.5 mm |
| 21 | mug | ✓ | — | — | — | 26.6 mm | 16.3 mm |

### NOCS / Real275

| obj | name | BOP idx | models_info (BOP) | override | **measured** | `h` | `ε` |
|---|---|---|---|---|---|---|---|
|  | bottle_red_stanford | n/a | n/a | continuous (Oryon) | `SO(2)` | 13.8 mm | 16.6 mm |
|  | bottle_shampoo | n/a | n/a | continuous (Oryon) | `SO(2)` | 4.9 mm | 18.4 mm |
|  | bottle_shengjun | n/a | n/a | continuous (Oryon) | `SO(2)` | 13.4 mm | 16.4 mm |
|  | bowl_blue_white_chinese | n/a | n/a | continuous (Oryon) | `SO(2)` | 11.8 mm | 15.7 mm |
|  | bowl_shengjun | n/a | n/a | continuous (Oryon) | `SO(2)` | 11.6 mm | 17.2 mm |
|  | bowl_white_small | n/a | n/a | continuous (Oryon) | `SO(2)` | 4.3 mm | 15.0 mm |
|  | camera_canon_len | n/a | n/a | continuous (Oryon) | — | 27.0 mm | 18.2 mm |
|  | camera_canon_wo_len | n/a | n/a | continuous (Oryon) | — | 23.9 mm | 15.8 mm |
|  | camera_shengjun | n/a | n/a | — | — | 15.9 mm | 15.0 mm |
|  | can_arizona_tea | n/a | n/a | continuous (Oryon) | `SO(2)` | 8.6 mm | 16.1 mm |
|  | can_green | n/a | n/a | continuous (Oryon) | `SO(2)` | 15.5 mm | 19.3 mm |
|  | can_lotte_milk | n/a | n/a | continuous (Oryon) | `SO(2)` | 11.6 mm | 15.0 mm |
|  | laptop_air_xin | n/a | n/a | — | `C2`, order 2 | 39.7 mm | 40.0 mm |
|  | laptop_alienware | n/a | n/a | — | `C2`, order 2 | 26.2 mm | 45.7 mm |
|  | laptop_mac_pro | n/a | n/a | — | — | 73.4 mm | 45.2 mm |
|  | mug_anastasia | n/a | n/a | — | — | 32.5 mm | 15.0 mm |
|  | mug_brown_starbucks | n/a | n/a | — | — | 22.4 mm | 15.0 mm |
|  | mug_daniel | n/a | n/a | — | — | 31.0 mm | 15.0 mm |

### 8.1 Where `BOP idx` and the declaration columns disagree

`BOP idx` and `models_info`/`override` contradict each other on 15 of the 75 objects, in both
directions. Neither direction is a mistake; each has one cause.

**`BOP idx` ✓ but nothing declared — 10 objects.** `symmetric_obj_ids` is a bare list of integers
in `dataset_params.py`; it carries no transformations, so an object can be on it and have an empty
`models_info` row. The emptiness is not BOP withholding something — the two annotations answer
different questions (§6). The list marks **view ambiguity**, which ADI absorbs by nearest-neighbour
matching and which needs no transformation; `models_info` holds **exact self-transformations**,
which MSSD/MSPD need because they minimise over them. A mug with a handle is ambiguous whenever
the handle is hidden and exactly symmetric never, so it belongs on the first and not in the second.

| dataset | obj | name | measured |
|---|---|---|---|
| YCB-V | 14 | mug | — |
| LINEMOD | 7 | cup | — |
| TOYL | 3 | mug | `SO(2)` |
| TOYL | 4 | mug | `SO(2)` |
| TOYL | 5 | mug | `SO(2)` |
| TOYL | 6 | mug | `SO(2)` |
| TOYL | 8 | plastic bottle | `SO(2)` |
| TOYL | 17 | can | `SO(2)` |
| TOYL | 18 | can | `SO(2)` |
| TOYL | 21 | mug | `SO(2)` |

The measurement splits these 10 along exactly that distinction: eight measure as bodies of
revolution and two are ambiguous without being symmetric — YCB-V 14 `mug`, whose handle moves
29.6 mm against `ε` = 15.0, and LINEMOD 7 `cup`. That is the arrangement §6 describes, not a gap.

**`BOP idx` ✗ but a declaration exists — 5 objects, all YCB-V, all FoundationPose.** The split
columns show this without argument: `models_info (BOP)` is `—` for every one of them and the whole
declaration sits in `override`.

| obj | name | `models_info (BOP)` | `override` |
|---|---|---|---|
| 2 | cracker box | — | discrete ×8 (FP) |
| 3 | sugar box | — | discrete ×8 (FP) |
| 4 | tomato soup can | — | continuous + discrete ×1 (FP) |
| 6 | tuna can | — | continuous + discrete ×1 (FP) |
| 9 | potted meat can | — | discrete ×8 (FP) |

The set arithmetic agrees: `apply_ycbv_symmetry_overrides()` writes {1, 2, 3, 4, 6, 9, 13, 18, 21}
and `symmetric_obj_ids['ycbv']` is {1, 13, 14, 16, 18, 19, 20, 21}; the difference is precisely
these five. LINEMOD and TOYL have no case of this direction at all, and Real275 cannot produce one
— it has no `BOP idx`.

**The two directions lose on opposite metrics**, because the two annotations feed different ones:

| | `ADD(S)-0.1d` | MSSD / MSPD (AR) |
|---|---|---|
| ✓, nothing declared (10) | already ADI — no loss | no transformation to minimise over — **loses** |
| ✗, declared (5) | not on the ADI list, so plain ADD — **loses** | FoundationPose transforms already applied — no loss |

Only the first row is ours to fix, and what it moves is AR. The second is out of reach of this
document's annotation: these five already carry a transformation, and under BOP's rule `ADD(S)`
branches on `symmetric_obj_ids`, not on `models_info` (§6; this repository's default,
`ADI_FROM_BOP=0`, branches on the carried transformation instead and scores them with ADD-S).

## 9. The full rotation group

The census reports the orders that pass about **one** fitted axis. That is the principal cyclic
subgroup `C_n`, and for anything prismatic it is not the whole group:

| shape | group | order | elements |
|---|---|---|---|
| brick, three distinct edge lengths | `D2` (Klein four-group) | 4 | `I` + three perpendicular half-turns |
| prism with a square cross-section | `D4` | 8 | `I` + `C4` about the principal axis + four perpendicular half-turns |
| cube | `O` | 24 | three 4-fold, four 3-fold and six 2-fold axes |
| body of revolution | `SO(2)` | ∞ | every rotation about the axis |

The same object therefore has several equally correct descriptions — a square-section box is
"4-fold about the long axis", "2-fold about each of three axes plus the 4-fold", or simply
"8 elements" — and the shipped annotations use different ones, which is why they look
inconsistent. The FoundationPose override writes **8 matrices** for a brick, but
`euler_matrix(rx, ry, rz)` over `rx, ry, rz ∈ {0, π}` yields only **4 distinct rotations**:
identity and a half-turn about each of x, y, z. It is `D2` written with every element twice.
BOP ships `symmetries_discrete ×7` for YCB-V 16 `wood block`, which with identity is `D4`,
order 8. For YCB-V 21 `foam brick` BOP ships `×1`, i.e. `C2` of order 2, FoundationPose replaces
it with `×8` = `D2` of order 4, and the measurement below gives `D4` of order 8. Three sources,
three answers, one object.

### How the group is recovered

The principal axis comes from the census fit; the secondary axes are 2-folds fitted from the
principal inertia directions and kept when they are at least 60° from the principal axis and from
each other. One accepted perpendicular half-turn already promotes `C_n` to `D_n` — two of them
generate the third — so the order doubles.

Two details decide the outcome. First, `D_n` needs the axes **concurrent** as well as
perpendicular, and fitting them independently does not give that: each fit returns the point of
its own axis nearest the origin, and averaging three such points lands at `2c/3`, not at the
centre `c`. The centre has to be least-squared out of the three lines. Skipping that reports
YCB-V 9 and 21 as single-axis when they are not. Second, two fits landing within 15° of each
other are one axis found twice, not two — TOYL 19 `basket` and NOCS `laptop_air_xin` do exactly
that (1.5° and 1.8° apart), and counting them would report a `D2` that is not there.

### Acceptance is scored on the group, not on the generators

Two perpendicular half-turns generate a third that nobody fitted, and on a shape that is not
really symmetric that third element is where it breaks. TOYL 9 `croc` is admitted at all only
because `ε` grows to 30.4 mm on a 304 mm object; its two fitted half-turns pass individually, but
the `D2` they generate has an implied third element at 33.9 mm. Scoring the generators alone
promoted it; scoring the closure returns it to `C2`.

Every entry in `HAUS_DISCRETE` has had **every element of its group** re-scored from the model
mesh in millimetres — 47 of 47 within tolerance — and `detect_symmetry.py --emit` refuses to
print a table that fails that check.

### Result

Measured under the **BOP criterion** (§2), because that is the rule the `HAUS_*` tables are built
from. `+ perpendicular 2-folds` counts the accepted secondary axes; `worst h` is the largest
Hausdorff displacement over every element of the group.

| object | name | shipped annotation (source) | principal | + perpendicular 2-folds | **group** | order | worst `h` | `ε` |
|---|---|---|---|---|---|---|---|---|
| toyl/15 | milk carton | discrete ×1 (BOP) | `C6` | 2 | **`D6`** | 12 | 25.9 mm | 26.3 mm |
| ycbv/21 | foam brick | discrete ×8 (FP) | `C4` | 2 | **`D4`** | 8 | 13.4 mm | 15.0 mm |
| ycbv/7 | pudding box | — | `C4` | 2 | **`D4`** | 8 | 14.1 mm | 15.0 mm |
| ycbv/8 | gelatin box | — | `C4` | 2 | **`D4`** | 8 | 9.9 mm | 15.0 mm |
| toyl/1 | remote | — | `C2` | 2 | **`D2 (Klein)`** | 4 | 11.6 mm | 15.2 mm |
| toyl/14 | cracker box | — | `C2` | 2 | **`D2 (Klein)`** | 4 | 4.4 mm | 27.5 mm |
| toyl/16 | plastic container | discrete ×1 (BOP) | `C2` | 2 | **`D2 (Klein)`** | 4 | 11.0 mm | 21.3 mm |
| toyl/2 | magazine | — | `C2` | 2 | **`D2 (Klein)`** | 4 | 12.0 mm | 21.9 mm |
| ycbv/2 | cracker box | discrete ×8 (FP) | `C2` | 2 | **`D2 (Klein)`** | 4 | 7.2 mm | 27.0 mm |
| ycbv/3 | sugar box | discrete ×8 (FP) | `C2` | 2 | **`D2 (Klein)`** | 4 | 5.2 mm | 19.8 mm |
| ycbv/9 | potted meat can | discrete ×8 (FP) | `C2` | 2 | **`D2 (Klein)`** | 4 | 6.2 mm | 15.0 mm |
| lm/10 | eggbox | discrete ×1 (BOP) | `C2` | 0 | **`C2`** | 2 | 11.3 mm | 16.5 mm |
| lm/11 | glue | discrete ×1 (BOP) | `C2` | 0 | **`C2`** | 2 | 9.2 mm | 17.6 mm |
| lm/12 | holepuncher | — | `C2` | 0 | **`C2`** | 2 | 13.3 mm | 15.0 mm |
| nocs/laptop_air_xin_norm | laptop air | — | `C2` | 0 | **`C2`** | 2 | 39.7 mm | 40.0 mm |
| nocs/laptop_alienware_norm | laptop alienware | — | `C2` | 0 | **`C2`** | 2 | 26.2 mm | 45.7 mm |
| toyl/19 | basket | discrete ×1 (BOP) | `C2` | 0 | **`C2`** | 2 | 9.6 mm | 33.8 mm |
| toyl/9 | croc | — | `C2` | 0 | **`C2`** | 2 | 26.5 mm | 30.4 mm |
| ycbv/12 | bleach cleanser | — | `C2` | 0 | **`C2`** | 2 | 16.2 mm | 26.0 mm |
| ycbv/17 | scissors | — | `C2` | 0 | **`C2`** | 2 | 12.5 mm | 20.4 mm |
| ycbv/19 | large clamp | discrete ×1 (BOP) | `C2` | 0 | **`C2`** | 2 | 6.6 mm | 17.5 mm |
| ycbv/20 | xl clamp | discrete ×1 (BOP) | `C2` | 0 | **`C2`** | 2 | 6.9 mm | 21.7 mm |
| ycbv/5 | mustard bottle | — | `C2` | 0 | **`C2`** | 2 | 3.6 mm | 19.6 mm |


**12 objects come out `C2`, 7 come out `D2`, 3 come out `D4` and one `D6`**, and 24 more are
bodies of revolution. All four objects the FoundationPose override declares `D2` (YCB-V 2, 3, 9,
21) are confirmed — YCB-V 21 `foam brick` as `D4`, order 8, one order above the `D2` its eight
matrices encode. YCB-V 7 `pudding box` and 8 `gelatin box` come out `D4` and no source declares
anything for them at all. TOYL 15 `milk carton` comes out `D6`, order 12, against the single
transform TOYL ships.

Four of those carry a caveat, and they are in the tables as measured:

* **YCB-V 7 and 8** are 4-fold only because `ε` floors at 15 mm — `h` at `n = 4` is 14.1 and
  9.9 mm, just below the floor.
* **TOYL 15** reaches `D6` because `ε` = 26.3 mm on a 262 mm carton admits a 3-fold at 25.9 mm.
* **YCB-V 16 `wood block`** does not appear above at all: under the BOP criterion every order
  passes and it is declared a body of revolution, `SO(2)`, where BOP itself ships `D4`. Under the
  union rule its entry ends up with BOP's 7 discrete transforms *and* a continuous axis.

All four are step-1 artefacts of the kind BOP removes by hand in step 2, which has no numeric
form and is not reproduced here.

### What the evaluator does with it

`HAUS_DISCRETE` stores the **generators** about one common point and
`evaluator._group_transforms()` closes them into the group. Two things make that work:

* The stored axes are rounded to four decimals, so they are only nearly orthonormal and the
  closure would run away — a product of two half-turns about axes 0.5° off perpendicular is 0.5°
  off the third, so it never matches and never terminates. The enumerator snaps the axis set to
  the nearest exact orthonormal frame first.
* Points are in **model millimetres**, the frame `models_info.json` uses and the frame
  `misc.get_symmetry_transformations()` reads `offset` in. The fit works in a centroid-centred,
  diameter-normalised frame; a silent slip between the two leaves a table that still loads and
  still runs while minimising over rotations that do not map the model onto itself. `--emit`
  converts, then re-scores from the model mesh to prove the conversion.

These tables are the default (`SYM_MODE=hausdorff`).
