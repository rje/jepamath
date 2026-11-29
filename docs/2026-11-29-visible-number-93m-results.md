# 93M visible-inventory pilot

The frozen RGB reader recovered 318 of 320 displayed inventories across the first four geometrically qualified layouts per cell (99.375%, whole-layout 95% interval 98.44%–100%). The required result was 320/320. The 94M confirmation remained unrendered, no trained target encoder saw these images, and the visible study incurred no cloud cost. A total of 421 candidate layouts were examined and 405 failed the geometric sampling criteria. All eight layouts retained before the original enumeration limit were reconstructed byte-for-byte with the original native library and llvmpipe Vulkan driver before the enumeration continued.

| Inventory | All displays recovered | Queries recovered | Candidate bank displays recovered |
| --- | ---: | ---: | ---: |
| Two | 80/80 | 16/16 | 64/64 |
| Three | 160/160 | 32/32 | 128/128 |
| Four | 78/80 | 14/16 | 64/64 |

Both errors were four-object green queries counted as three. The 128-pixel image for seed 93010039 has visible core areas of 18, 8, 11 and 12 pixels. The fixed foreground reader connected the 18- and 12-pixel pieces. For seed 93030043, the corresponding core areas were 45, 9, 13 and 17 pixels, and the 9- and 17-pixel pieces connected. Every core pixel of all eight objects exceeded the unchanged threshold. Each source RGB crop shows four objects. A faint link at the threshold joined distinct object footprints under eight-neighbor connectivity. As an exploratory diagnostic at the original threshold, four-neighbor connectivity separated the pieces in 93030043, showing that its joining pixels touched diagonally. Seed 93010039 remained merged under four-neighbor connectivity, indicating that its joining pixels also shared an edge. The two failures involved different size scales and different shape templates. The 16-layout pilot does not establish a color-specific effect.

When comparing each query to four bank examples per class, the component-count reader gave 100% balanced choices for two versus three and 93.75% for three versus four. Foreground area, perimeter and span yielded balanced scores of 56.25%, 56.25% and 59.38% for two versus three, and 50.0%, 53.13% and 57.81% for three versus four. These are descriptive development controls.

[Archived RGB, enlarged crops and corresponding object outlines](/mnt/data/jepamath/visible-number-94m/development-error-contact.png) · [Raw RGB audit](/mnt/data/jepamath/visible-number-94m/development-check.json) · [Per-object diagnostic](/mnt/data/jepamath/visible-number-94m/development-error-mechanisms.json) · [Physical and image controls](/mnt/data/jepamath/visible-number-94m/development-controls.json)
