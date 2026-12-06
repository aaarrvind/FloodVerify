# Vision week (28 Nov – 4 Dec): post-hoc notebooks

Everything in this folder is post-hoc: it was run after the single Nepal test and changes neither the final model
(M1 siamese U-Net, weighted cross-entropy, seed 0, epoch 12, T = 1.133) nor any pre-registered result. The vw notebooks
pin the repository commit they ran on (vw01 at `1d5e300`, vw02–vw05 at `63b0deb`), read existing results without
changing them, and write only to their own Drive folder (paths relative to `MyDrive/MAAI 902 X 901 PROJECT/`).
The notebooks that run the model (vw01, vw02, and the teammate's V4) first reproduce the frozen numbers (Florence
pixel 0.3633; Nepal pixel 0.4151, building 0.4434, building recall 0.7641) and stop if they differ; vw04b and vw05
instead check that recomputed building counts match the evidence files.
Outputs are kept as they ran. No data or checkpoints are in git.

## Notebooks (Aravind)

| Notebook | Task | What it does | Drive output |
| --- | --- | --- | --- |
| `vw01_counting_check_and_uncertainty.ipynb` | V1, V2 | Counting on true masks (labelled L, true-mask regions G, predicted regions P); M1 with 4 flips and SegFormer MiT-B1 once; adds `uncertainty_model` and `uncertainty_tta` to the evidence; cell AUROC | `vision_week/01/`, `evidence_predicted/m1_siamese_unet_ce_s0_unc/` |
| `vw02_intervals_none_claims_seeds_risk_coverage.ipynb` | V1, V2 | Parent-image intervals; RSCC claims and lost "none" claims; seed disagreement; risk–coverage. Also rebuilds the vw01 files that did not reach Drive (see notes) | `vision_week/02/` |
| `vw03_undercount_intervals.ipynb` | V1 | Intervals for G/L, P/G, P/L, merging shares, density bins and cell agreement; true-mask evidence | `vision_week/03/` |
| `vw04_claim_unit_v3_rule_1dec.ipynb` | V3 | Claim-unit study with the rule as of 1 Dec. Kept as history; not used in the paper | `vision_week/04/` (1 Dec tables) |
| `vw04b_claim_unit_final_rule.ipynb` | V3 | The same study with the final 2 Dec rule, loaded from the sealed `round2_rule.json` and checked by SHA-256. **Use these numbers for the paper** | `vision_week/04_rule_2dec/` |
| `vw05_round2_verdicts_sealed.ipynb` | Round 2 | Writes `round2_rule.json` before any verdict, then the sealed R1 and R3 verdicts for the 144 Florence and Nepal round-2 claims, without printing them | `vision_week/04/` (round-2 files) |
| `vw06_unseal_check.ipynb` | Round 2 | Read-only check before unsealing: hashes, files changed after the seal, columns and verdict words. Committed without outputs; its run reported all checks OK | none |

## Notebooks (vision teammate)

| Notebook | Task | Drive output |
| --- | --- | --- |
| `V1_recall_size_resolution.ipynb` | V1: recall by building size and crowding; resolution ladder | `vision_week/V1_size_resolution/` |
| `V4_tta_adabn.ipynb` | V4: test-time augmentation and AdaBN under a rule fixed on Florence; nothing adopted | `vision_week/V4_tta_adabn/` |
| `V5_captioner_round2.ipynb` | V5: Qwen-VL captioners on the 250 round-2 cells | `vision_week/V5_captioner/` |
| `V6_label_inventory.ipynb` | V6: scan of 1,500 xBD label files (300 per event); labels hold building polygons only | none |

## Fingerprints (SHA-256)

- Round-2 manifest `vision_week/V5_captioner/claims_manifest.csv`: `7d9e1047a70c774445616477f3815a7bc5a2dc784ff332508885caa87a741b01`
- R3 rule code in `round2_rule.json`: `ba2e4915e335c3d2d15f04e94444bd398a5ab480a024fb8243359c108fc1a751`
- Sealed verdicts `round2_verdicts_SEALED.csv`: `2ed214b2c0533439f6d5de7d27950df0cf309efffb02815f7297e5fe53d6c721`
- NLP final labels `final_labels.csv`: `8b3deb32e7876b40d3fb0f1b2a1df7729a6b8447e0e251c05e03003b100c6028`

## Optional evidence fields

`vw01` adds two optional per-cell fields to the predicted evidence in `evidence_predicted/m1_siamese_unet_ce_s0_unc/`:

- `uncertainty_model`: share of predicted-building pixels on which M1 and SegFormer MiT-B1 (seed 0) predict different classes.
- `uncertainty_tta`: mean variance, over four flipped inputs, of the probability of M1's predicted class (at most 0.25).

They are not listed in `evidence/schema/evidence.schema.json`. The schema does not forbid extra cell properties, so
files with these fields still validate, and readers that ignore them are unaffected.

## Notes

- `vw01` released the Colab runtime straight after writing, so several files never reached Drive. `vw02` rebuilt
  `cell_signals_with_labels.csv`, all 4,660 `_unc` evidence files and the masks archive, and every later vw notebook
  that writes to Drive ends with `drive.flush_and_unmount()`.
- `vision_week/04/` is the sealed round-2 folder and must not be written to. `vw04b` only reads it.
