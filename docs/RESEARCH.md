# V14.4–V14.5: Resolution and spatial failure analysis

## Question and method
The study compares V8-R1 (ResNet-18 encoder with a U-Net-style decoder) and the exploratory Balance checkpoint at 320 and 512 input resolutions using 208 original C5 image–mask pairs. The 52-image small stratum is defined by prepared 320-pixel annotation foreground (1–760 pixels), not measured lesion diameter. Of the other frames, 154 are positive and two negative. C5 is previously exposed development evidence; independent patient/procedure grouping has not been established.

All arms use the same verified native labels, aspect-preserving letterbox, ImageNet normalization, and inclusive sigmoid threshold of 0.50. Masks are projected back to native coordinates for scoring. V14.5 reproduced the four V14.4 configurations on CPU, matching 832 area and overlap records.

## Results
The aggregate table is in [results/v145_aggregate.csv](../results/v145_aggregate.csv). Dice and IoU in the small stratum are means over the 52 small-mask positives. Zero overlap means no shared foreground pixel, not a clinical missed diagnosis.

- V8-R1 320 to 512: small zero-overlap failures fell from 17 to 6; small Dice rose from 0.266743 to 0.376582. All six remaining failures had nonempty, off-target predictions; median nearest gap was 135.2 native pixels.
- Balance 512 relative to V8-R1 512: small Dice was higher by about 0.0134; zero-overlap failures increased by three in small positives and seven in all positives. No previously missed positive overlap was recovered at the zero-overlap criterion.
- Across the two negative images, Balance 512 removed 77,484 V8-R1 false-positive pixels and added 2,144 elsewhere (net 75,340 fewer). Both still had false foreground. This does not estimate clinical specificity.
- The preserved 320 baseline remains the frozen engineering reference. The 512 configurations remain experimental.

## Limitations
The experiment is retrospective and dataset-specific; C5 is not a final independent holdout. The study used only two negative images; frame-level observations may be correlated. Native label grayscale values and decoded duplicate annotation disagreements are additional uncertainty signals. Spatial diagnostics identify where predictions failed, not why model features behaved that way. No prospective study or patient outcome measurement was performed. Neither medical deployment readiness nor commercial superiority is demonstrated.

## Reproducibility scope
The original 2026 research report and aggregate measurements inform this public summary. The code in this snapshot permits synthetic mask diagnostics and inspection of the model architecture. The original weights, source dataset, frame-level artifacts, and complete experimental pipeline are not redistributed; full historical model replay is therefore not reproducible from this repository alone. The included tests verify software behavior only.
