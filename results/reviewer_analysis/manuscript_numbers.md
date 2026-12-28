# Reviewer-robustness numbers (auto-generated from saved benchmark artefacts)

Table V reproduction: 40/40 values match.

## Paired tests (images as pairs; Holm within family)
- ViT-B16_IDRiD Integrated Grad. − Grad-CAM (insertion): Δ = +0.0648 [+0.0273, +0.1014], n = 83, Wilcoxon p = 0.000934, Holm p = 0.0056, r = +0.42
- ViT-B16_IDRiD Integrated Grad. − Grad-CAM (deletion): Δ = +0.0561 [+0.0071, +0.1044], n = 83, Wilcoxon p = 0.0352, Holm p = 0.141, r = +0.27
- Swin-T_IDRiD Integrated Grad. − Grad-CAM (insertion): Δ = -0.0430 [-0.0765, -0.0107], n = 83, Wilcoxon p = 0.0352, Holm p = 0.141, r = -0.27
- Swin-T_IDRiD Integrated Grad. − Grad-CAM (deletion): Δ = +0.0156 [-0.0126, +0.0443], n = 83, Wilcoxon p = 0.298, Holm p = 0.597, r = +0.13
- ViT-B16_APTOS Integrated Grad. − Transf. Attr. (insertion): Δ = +0.0663 [+0.0419, +0.0905], n = 131, Wilcoxon p = 5.4e-08, Holm p = 3.78e-07, r = +0.55
- ViT-B16_APTOS Integrated Grad. − Transf. Attr. (deletion): Δ = -0.0251 [-0.0490, -0.0019], n = 131, Wilcoxon p = 0.0127, Holm p = 0.0634, r = -0.25
- Swin-T_APTOS Integrated Grad. − Grad-CAM (insertion): Δ = +0.0015 [-0.0312, +0.0325], n = 131, Wilcoxon p = 0.508, Holm p = 0.597, r = +0.07
- Swin-T_APTOS Integrated Grad. − Grad-CAM (deletion): Δ = -0.1041 [-0.1243, -0.0835], n = 131, Wilcoxon p = 3.29e-15, Holm p = 2.63e-14, r = -0.79
- ViT-B16_APTOS Transf. Attr. − Grad-CAM (insertion): Δ = +0.0050 [-0.0144, +0.0234], n = 131, Wilcoxon p = 0.597, Holm p = 0.597, r = +0.05
- ViT-B16_APTOS Transf. Attr. − Grad-CAM (deletion): Δ = -0.0432 [-0.0638, -0.0225], n = 131, Wilcoxon p = 5.93e-05, Holm p = 0.000119, r = -0.40

## Rank of Integrated Gradients / selected explainer by grade (1 = best insertion)
- ViT-B16_IDRiD: IG G0:1, G1:1, G2:1, G3:1, G4:1 | selected G0:2, G1:2, G2:2, G3:3, G4:2
- Swin-T_IDRiD: IG G0:4, G1:4, G2:2, G3:1, G4:1 | selected G0:1, G1:1, G2:1, G3:2, G4:2
- ViT-B16_APTOS: IG G0:1, G1:1, G2:1, G3:1, G4:1 | selected G0:3, G1:2, G2:3, G3:3, G4:3
- Swin-T_APTOS: IG G0:1, G1:4, G2:1, G3:1, G4:2 | selected G0:2, G1:1, G2:2, G3:2, G4:1

## Seed stability
- ViT-B16_IDRiD: Kendall W = 1.0; selected explainer stable across seeds: True
- Swin-T_IDRiD: Kendall W = 1.0; selected explainer stable across seeds: True
- ViT-B16_APTOS: Kendall W = 0.956; selected explainer stable across seeds: False
- Swin-T_APTOS: Kendall W = 0.956; selected explainer stable across seeds: True

## Test κ, bootstrap 95% CI
- Swin-T_IDRiD: κ = 0.6002 [0.459, 0.722] (n = 103)
- ViT-B16_IDRiD: κ = 0.6454 [0.506, 0.756] (n = 103)
- Swin-T_APTOS: κ = 0.8858 [0.846, 0.920] (n = 366)
- ViT-B16_APTOS: κ = 0.9070 [0.876, 0.934] (n = 366)