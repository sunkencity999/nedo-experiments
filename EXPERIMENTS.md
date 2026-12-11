# Experiment index

| id | question | status | verdict |
|---|---|---|---|
| [000](experiments/000-baseline/REPORT.md) | Does the published NeDO benchmark reproduce locally on the RTX 5090? | done | ✅ Yes — two-layers 0.328 ms/iter (beats paper's 4090 numbers), teapot-flat (unseen tet energy) residual 6.1e-08 |
| [001](experiments/001-orthotropic-ply/REPORT.md) | Does the pretrained optimizer descend an **unseen orthotropic composite-ply membrane energy** without retraining? | done | ✅ Yes — zero-shot stable through 20:1 anisotropy, physically correct fiber-angle drape (edge-sag ratio 0.64 @5:1 / 0.42 @20:1, 45° rotation verified), out-converges GD+LS on all 4 unseen energies |
