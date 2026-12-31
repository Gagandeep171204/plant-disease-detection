# Leaf Check model card

**Use.** Educational screening of one leaf from a supported crop. The index in resources/classes.json defines the ordered 38 possible crop and condition pairs. Blueberry, raspberry and soybean have healthy examples only. Other crops such as orange and squash lack healthy examples. Never assume full disease coverage for any crop.

**Evidence.** Refer to the [dataset audit](dataset.md). After selection, production/metadata.json identifies the architecture, version, preprocessing and score threshold. production/metrics.json holds the independent accuracy, macro F1, minimum recall, top-three accuracy and confusion matrix. A training preview has no production status.

**Release criteria.** Require all classes, test accuracy above 90%, macro F1 at least 0.90, minimum class recall at least 0.75 and local warm p95 under two seconds without Grad-CAM and four seconds with it. Check the artifact checksums against the trusted revision.

**Limitations.** A model can be confident about an unsupported crop or a non-leaf image. Photos in controlled conditions may not reflect farms. An overlay identifies regions influencing the score. It cannot confirm an infection. No external field accuracy has been measured.

**Guidance.** Resources provide preliminary scouting suggestions with links to [UC IPM](https://ipm.ucanr.edu/agriculture/), [Minnesota Extension](https://extension.umn.edu/solve-problem/plant-diseases) and [USDA APHIS](https://www.aphis.usda.gov/plant-pests-diseases/citrus-diseases/citrus-greening). These entries have not undergone independent agronomic review. Confirm locally before taking management action.
