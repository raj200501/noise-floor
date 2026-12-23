**Synthetic data.** The rows are marked synthetic; these are not model results.

| Rank | Entry | Score | Rank interval | Could rank first |
|---:|---|---:|:---:|:---:|
| 1 | synth-beta | 0.658 | 1 to 3 | yes |
| 2 | synth-alpha | 0.636 | 1 to 3 | yes |
| 3 | synth-gamma | 0.633 | 1 to 3 | yes |
| 4 | synth-delta | 0.461 | 4 to 4 | no |

1 of 3 adjacent orderings are supported: their paired 95% interval excludes zero.

| Higher | Lower | Gap | Interval | Supported |
|---|---|---:|:---:|:---:|
| synth-beta | synth-alpha | +0.022 | [-0.044, +0.089] | no |
| synth-alpha | synth-gamma | +0.003 | [-0.067, +0.072] | no |
| synth-gamma | synth-delta | +0.172 | [+0.101, +0.243] | yes |
