# 81M fit completion

The direct 73M experts passed both 80M open and opaque stages. On the direct 79M matched loaded/empty task, their late loaded/empty accuracies were 87.5%/16.0% and 72.5%/49.2% for seeds 0 and 1. These results activated this preregistered comparison. Each JEPA parent used its corresponding intact late head. Both parents saw the same matched fit indices and swaps.

| Parent | Treatment | Mean objective at 5k | 30k | 100k | 100k SHA-256 |
|---|---|---:|---:|---:|---|
| plain0 | true | 0.58571 | 0.55265 | 0.54378 | f1838801bc12f0c57810b73390cf652828df3ba54b9861c6c0dcfdadf4caed9c |
| plain0 | swapped | 0.68343 | 0.66272 | 0.65562 | 4d7c5ee085045a1b6b47150040172cbe274b286fc8c6c1d7bedf98916e69c426 |
| plain1 | true | 0.49375 | 0.48093 | 0.47677 | c0d9da84a27c3a9b23b7f5eaa00c784516be021e974728e276a3c9f368da1502 |
| plain1 | swapped | 0.57694 | 0.56524 | 0.56297 | b6bdcbb12d83db811d14a359bef7dcadf21b80ee6243a8e9294fb516c39d7414 |

Both 100k heads per parent were restored independently from their exact files, and training provenance was checked against manifest SHA-256 `8e83fc051d120ca3613674a87684a52a0d907f362adc1190b2b288822b515306`. The reported objective is the mean of the preceding 1,000 sampled fit steps. Distinct teacher assignment changes its interpretation across arms. Independent 82M and 83M scores are required to establish transfer and retention.

Cloud supervision verified terminal teardown for both jobs. Combined recorded charge was $0.4100.

The input-only fit audit found that all 4,096 late 81M queries and all 6,144 late 73M rehearsal queries selected the at-rest branch. Every 81M loaded/empty pair differed in at least 36 of the 2,048 history-grid entries. Hopper filling removed all source-hopper signal from actual teachers, including the overlap with retained patch tokens in 84 of 2,048 paths.

81M and its independent 82M matched-claw panel share the default Vulkan launch policy, renderer source and native binary. The independent 83M ordinary/screened retention panel uses the explicit Mesa llvmpipe Vulkan driver, matching 80M. On a separate developer fixture, default Vulkan and llvmpipe differed in 0.37% of movie channel values.

The [training protocol](2026-11-29-payload-history.md) and [independent assessment protocol](2026-11-29-history-confirm.md) specify the design and decision rules.
