# SurgiTrack Module Validation

Audit and implementation date: 2026-11-15. Audited base commit: `f8cf573694b7a29b6e5f25c24139be8d10c2b536`.

**Current status:** the three priority fixes are implemented: bank parent consistency, expiry before association, and threshold-aware assignment. All 15 focused regression tests pass. The broader audit now reports **11 PASS, 3 FAIL, 0 ERROR**; the remaining failures concern Lost recovery and exchange candidate scope. Architecture/training differences and unspecified choices still prevent an exact-reproduction claim. Performance effects remain unmeasured.

## Implemented priority fixes

Changes are in [hbgm.py](scripts/hbgm.py); supporting records are registered as [ANA05_hbgm-priority-fixes](experiments/analysis/ANA05_hbgm-priority-fixes/notes.md).

1. **Hierarchy:** `_set_slot()` allocates fresh visibility and intracorporeal IDs when an existing track changes its intraoperative parent. Initial allocation retains already-fresh IDs. An explicit Lost-holder merge transfers the holder's complete ID tuple. This policy covers overflow migration, class-consensus changes, and recovery into an occupied slot; emitted history is preserved.
2. **Expiry:** `_expire_lost()` runs before association pools are assembled, and again for newly Lost tracks after matching. Age is measured from the last matched frame. The boundary is inclusive: age equal to `lost_sec` can retain IDs; strictly greater age becomes OOCV. Expiry also runs between keyframes, while recovery still follows the configured keyframe schedule.
3. **Assignment:** only finite edges strictly below the threshold are eligible. The objective is maximum valid-match cardinality, then minimum total original cost. Eligible costs are affinely normalized to [0,1]; dummy unmatched choices cost `n+1`, where `n` is the smaller matrix dimension. Forbidden edges remain infinite. The smaller side is placed on rows to limit dummy-matrix memory. This shared policy also applies to BYTE, recovery, and vote assignments.

Verification: [test_hbgm_fixes.py](scripts/test_hbgm_fixes.py) passes 15 tests, including an independent exhaustive oracle for 192 seeded matrices, rectangular/empty/nonfinite/negative-cost cases, exact timeout boundaries at 1/25 fps, keyframe scheduling, bank reassignment paths, stitching, and nested-ID invariants over 600 synthetic frames.

```powershell
.\.venv\Scripts\python.exe -B scripts/test_hbgm_fixes.py
```

Tradeoffs: starting fresh descendants can increase fragmentation, and maximizing eligible matches can accept more marginal associations within the existing gates. These are explicit correctness/assignment policies, not measured HOTA improvements. Historical experiment outputs and selected parameters remain unchanged; new dataset runs require new experiment IDs. Old exact-score assertions against TRK13/TRK16 are historical expectations and need a fresh validation baseline with the corrected code.

## Scope and reference

Reviewed the linked [arXiv v3 paper](https://arxiv.org/pdf/2405.20333v3), including rendered equations and tables, against the source and DET07/DIR02/TRK16/TRK19 configurations. The [official repository](https://github.com/CAMMA-public/surgitrack) still advertises forthcoming code and contains presentation assets, so an author-implementation comparison was unavailable.

Compact reference specification: YOLOv7 with CrowdHuman/MOT20 pretraining and NMS 0.3; neighborhood crops with zero padding; EfficientNet-B0-derived Q/K/V; an attention/class operator head; sigmoid BCE in Eq. 5/Table 2, despite softmax in Eq. 4; spatial, cosine-direction, and class costs; five-second Lost handling and hierarchical identities. Kalman/appearance features are optional. Voting and adaptive recovery thresholds are described without a complete algorithm. WSL/SSL are separate training variants. Table 2 lists 132 epochs and 10/2/8 videos. [Sections 4–5 and Tables 2–5](https://arxiv.org/pdf/2405.20333v3#page=5).

The audit and follow-up used synthetic inputs only. No surgical frames, labels, cached features, trained weights, or TrackEval benchmarks were loaded. Existing test scores were not used to select changes. The production change is confined to `hbgm.py`; historical experiment results are preserved.

## Module-by-module assessment

| Module | Implementation evidence | Assessment |
|---|---|---|
| Detection | [train_det.py](scripts/train_det.py), [DET07 configuration](experiments/det/DET07_yolo11l-640_remap/args.yaml): YOLO11l, repository-documented COCO initialization, 640-pixel input, batch 16, 60-epoch limit, automatic optimizer. [cache_val.py](scripts/cache_val.py) line 66 and [cache_dets.py](scripts/cache_dets.py) line 58 use NMS 0.7. | Explicit substitution. Detector and suppression behavior differ; identical detections cannot be assumed. |
| Crop preparation | [crops.py](scripts/crops.py) lines 11–24; [train_direction.py](scripts/train_direction.py) lines 44–69. Neighborhood expansion, border zero filling, 224-pixel letterboxing; DIR02 uses `pad=0.5`. | Core mechanism consistent; border behavior passes a synthetic check. Padding amount and resize policy remain reconstruction choices. |
| Direction attention | [direction_model.py](scripts/direction_model.py) lines 25–45. Only K is image-dependent; Q/V are eight global learned vectors. Spatial tokens are averaged. | Material discrepancy from the described feature construction. Tensor shapes and pooling cannot be uniquely recovered from the article. See finding 1. |
| Operator head | Linear layer on direction features plus one-hot class, four logits; inference applies softmax. | Structure consistent. One-hot class encoding is an implementation choice. |
| Supervision/training | [train_direction.py](scripts/train_direction.py) lines 118–178. Multiclass cross-entropy, within-class operator weights for DIR02, early stopping. Recorded DIR01/DIR02 runs end at epochs 47/55. | Objective and stopping schedule differ. Adam, learning rate, batch size, weight decay, and plateau scheduling align with the stated recipe. No WSL/SSL pair construction or contrastive training exists. FSL reproduction does not require those separate variants. |
| HBGM association | [hbgm.py](scripts/hbgm.py), `_assign()` and `_cost()`. Threshold-aware assignment is fixed; direction distance remains halved; `w_conf=0`; selected configuration inherits `ensemble="wavg"`. | Assignment regression passes. Cost parameterization differences remain. |
| HBGM states/hierarchy | [hbgm.py](scripts/hbgm.py), `_set_slot()`, `_expire_lost()`, and `step()`. Shared state plus three IDs; restricted recovery/exchange candidates; bank migration. | Boundary and hierarchy regressions now pass. Candidate-scope findings remain open. |
| Post-processing | [hbgm.py](scripts/hbgm.py), `outputs()`, and [stitch.py](scripts/stitch.py). Linear interpolation plus S1/S2 stitching and S4 operator relabeling in TRK16. | Basic interpolation and the repaired hierarchy after selected stitching pass. Additional relabeling/merging rules remain repository extensions. |
| Evaluation/data | [convert_gt.py](scripts/convert_gt.py), [run_eval.py](scripts/run_eval.py), [run_hbgm.py](scripts/run_hbgm.py). Three perspectives, class-agnostic TrackEval, original-frame mapping, feature normalization. [labels.py](scripts/labels.py) excludes VID31. | Static wiring is coherent. Full metric execution was unavailable; corrected training uses nine videos. Exact data/recipe equivalence is unestablished. |

## Findings and supporting evidence

The failure examples and numeric `hbgm.py` line references below describe the audited base commit. Findings 2–4 have since been addressed by the implementation above; the other findings remain open.

### 1. Direction descriptors have an unverified, low-dimensional construction

In `direction_model.py:33–43`, Q and V are parameters shared across every input, while K comes from the image. Eight latent prototypes, a 256-dimensional width, and spatial mean pooling are local choices. The attention multiplication follows the displayed equation, but this alone does not validate the feature construction around it. The paper's prior interpretation also leaves ambiguity; replacing the module with an arbitrary transformer would not establish fidelity.

There is a concrete mathematical consequence of the current code:

```text
feature = mean_tokens(softmax(K @ Q.T / sqrt(d)) @ V)
        = alpha @ V, with sum(alpha) = 1 and alpha >= 0
```

Every raw descriptor lies in the affine hull of eight shared vectors: affine dimension at most seven, despite 256 output coordinates. The numerical probe confirms centered rank 7. L2 normalization can change the affine geometry but leaves the vectors in a linear span of dimension at most eight.

This does not prove feature collapse or insufficient capacity for operator classification. It identifies an architectural restriction that needs a controlled validation comparison. The probe evaluates the algebra with synthetic arrays; it is not a trained PyTorch forward-pass or accuracy test.

### 2. Identity-bank migration can violate the trajectory hierarchy — fixed

**Confirmed implementation defect; active when the bank is enabled.** `hbgm.py:168–186` can change `tr.iop` while preserving `tr.icorp` and `tr.vis`. Previously emitted history retains the old parent.

The synthetic case produces these `(time, visibility, intracorporeal, intraoperative)` rows:

```text
(0, 2, 2, 2)
(1, 2, 2, 1)
```

Intracorporeal ID 2 consequently belongs to two intraoperative IDs. The case uses an overflow track, followed by an exchange that frees a bank slot. The selected S1/S2/S4 post-processing leaves the conflicting mapping intact. This can invalidate nested trajectory semantics even when each perspective has no duplicate ID within a frame.

Implemented: bank reassignment starts fresh lower-level IDs unless continuing a Lost holder's complete tuple. Regression checks verify one parent per child and no within-frame ID collisions across complete output histories.

### 3. Expiry is checked after a stale track can match — fixed

**Confirmed ordering defect relative to the tracker's own age rule.** The live pool is built at `hbgm.py:244`; matching updates `last` at line 277; expiry is applied at lines 349–352. A successful match can therefore erase an already-exceeded timeout.

With the last detection at time zero, reappearance at 6 seconds at 1 fps, or 5.04 seconds at 25 fps, preserves all three IDs. A blank frame at that boundary would instead move the track to OOCV. Reappearance on the boundary thus changes the transition order's outcome.

Implemented: expire Lost tracks before assembling association pools, with elapsed time measured from their last match and expiry strictly beyond the threshold. Exact-boundary and first-expired-frame cases pass at 1/25 fps. The original demonstrated extension was one processing step.

### 4. Assignment filtering can discard a feasible second match — fixed

**Confirmed behavior; correction depends on the intended assignment objective.** `_assign()` at `hbgm.py:188–194` solves the unrestricted matrix, then drops selected pairs above threshold:

```text
cost = [[0.00, 0.79],
        [0.79, 0.81]], threshold = 0.80
```

It chooses the diagonal and retains only `(0,0)`. Both off-diagonal edges are valid, allowing two matches. This fails a maximum-cardinality, minimum-cost valid-assignment contract. The article does not specify its unmatched penalties or solver details, so this is not proof of disagreement with the authors' executable implementation.

Implemented: forbidden edges and dummy unmatched choices participate in a maximum-cardinality, minimum-cost optimization. The example now returns both off-diagonal matches; independent exhaustive checks confirm the objective on small matrices. This policy is explicit rather than a claim to recover an unspecified author implementation.

### 5. Recovery and exchange checks use narrower candidate sets

**Confirmed code restrictions; their exact intended breadth needs interpretation.**

- `hbgm.py:299` excludes Lost tracks from direction-only recovery. A same-class tool with cosine distance 0.6 and no box overlap fails the selected spatial/direction cost gate (`0.825 > 0.8`) despite satisfying `rec_thresh=1.0`. It creates a new identity after a two-second gap. This reproduces both without the bank and with the selected grasper capacity of three. The bank can sometimes mask the restriction, but does not always do so.
- `hbgm.py:290–297` checks exchange evidence only among leftover high-score detections above `new_thresh`. A different-class detection already matched to another track is ignored, even when its direction now coincides with an inactive tool's direction. The synthetic case leaves the old tool Lost rather than OOB.

The checks deliberately expose broad recovery/exchange contracts. These two findings are scope discrepancies, not claims that every alternative candidate policy is uniquely prescribed. Any revision needs one-to-one and collision constraints, and validation against false recoveries or false exchanges.

### 6. Additional differences prevent a literal configuration match

- **Loss ambiguity:** `CrossEntropyLoss` at `train_direction.py:144` implements softmax multiclass CE. It is not sigmoid BCE. The publication is internally inconsistent about the output/loss combination, so CE is a defensible interpretation, but cannot be labeled an exact implementation of its displayed loss. Compare explicitly documented objectives on validation, including weight placement.
- **Cost scaling:** `_cost()` uses `(1-w_dir)*(1-IoU) + w_dir*(1-cosine)/2 + w_conf*(1-confidence)`. The extra half can be absorbed into a redefined coefficient; it is not intrinsically invalid. However, `w_dir=0.25` has effective direction coefficient 0.125, and the confidence contribution is disabled by default. Parameter values are not directly interchangeable with a three-independent-weight formulation.
- **Ensembling:** current selected runs inherit weighted averaging. The optional vote code uses IoU, direction, and center-distance voters designed locally; it cannot be certified as the authors' voting algorithm. Do not infer a guaranteed gain from the publication's voting ablation.
- **Adaptive recovery:** recovery and same-direction thresholds remain fixed. No history-conditioned threshold-update rule is implemented; its exact reconstruction remains unresolved.
- **Extensions:** the identity bank combines local slot/overflow/merge policies with a capacity prior; S1–S4 and TRK19's keyframe scheduling are additional algorithms. `kf_sec` means keyframe interval, not Kalman filtering. Preserve a clearly labeled reference candidate when evaluating these additions.
- **Component evaluation:** `eval_direction_test.py:57–60` crops ground-truth boxes; tracking caches use predicted boxes. Its claim of exact Table 3 equivalence needs confirmation of the authors' component-evaluation inputs. Classification AP and embedding consistency also do not establish cross-instance discriminability.
- **Frame-rate evidence:** TRK19 repeats 1 fps validation detections/features to emulate a higher update frequency. This exercises scheduling but does not introduce genuine motion, detection jitter, or re-entry events between sampled frames. Its recorded pass does not validate performance on real 25 fps video.

## Executed checks and limits

Run the data-free audit with NumPy and SciPy installed:

```powershell
.\.venv\Scripts\python.exe -B scripts/validate_paper_modules.py --output PAPER_VALIDATION_RESULTS.json
```

[Runner](scripts/validate_paper_modules.py) and [current machine-readable evidence](PAPER_VALIDATION_RESULTS.json) are included. Original audit: **7 PASS, 7 FAIL, 0 ERROR**; after the priority fixes: **11 PASS, 3 FAIL, 0 ERROR**, across the same 14 checks. [Before](experiments/analysis/ANA05_hbgm-priority-fixes/before.json) and [after](experiments/analysis/ANA05_hbgm-priority-fixes/after.json) records preserve both source hashes and evidence. Remaining failures: Lost direction recovery with/without the bank, and matched-detection exchange scope. The attention PASS confirms the dimensional restriction, not fidelity or accuracy.

Passing checks cover stable identity, brief-loss recovery, recovery from established OOCV/OOB states, crop border filling, and linear interpolation. Exit code 1 intentionally reports outstanding failures. Source hashes are recorded for reproducibility.

Audit runtime: Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, CPU. This is separate from the pinned Python 3.11/CUDA training environment. Learned weights, source datasets, and external TrackEval dependencies were unavailable in this checkout, so model execution, benchmark reproduction, and GPU training were not validated. This is a targeted audit rather than exhaustive proof of correctness.

## Recommended validation sequence

1. **Completed:** resolve history-parent consistency and expiry ordering, and establish the gated-assignment contract. All focused regression tests pass; next measure the corrected tracker on validation under a new experiment ID.
2. Create a named reference configuration recording all effective defaults, detector/NMS settings, attention construction, loss, preprocessing, and training schedule. Keep extensions separately selectable.
3. Compare attention and loss alternatives with identical training data, crop policy, seeds, and checkpoint selection. Assess validation operator AP, same/different-instance separation, and tracking HOTA together.
4. Test recovery/exchange candidate policies on validation with fixed model outputs. Assess false merges as well as recovered tracks.
5. Investigate detector/NMS differences with fixed association settings. Verify label mapping and disclose the missing training video rather than assuming exact dataset equivalence.
6. Use genuine non-test video for high-frame-rate validation if available. Reserve the test set for the final requested evaluation after the pipeline is fixed.

These steps establish what can be corrected and tested. They do not promise recovery of the paper's scores or attribute the entire gap to any single module.
