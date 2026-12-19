| map (padded rows x channels) | out tiles | products per pass | mode | wrong outputs | ns per product | ns per pass |
|---|---|---|---|---|---|---|
| 96 x 32 | 1 x 1 | 9 | gathered | 0 of 1024 | 29.5 | 266 |
| 96 x 32 | 1 x 1 | 9 | view | 0 of 1024 | 50.1 | 450 |
| 160 x 64 | 2 x 2 | 72 | gathered | 0 of 4096 | 49.4 | 3556 |
| 160 x 64 | 2 x 2 | 72 | view | 0 of 4096 | 50.3 | 3618 |
| 192 x 128 | 2 x 2 | 144 | gathered | 0 of 4096 | 50.1 | 7209 |
| 192 x 128 | 2 x 2 | 144 | view | 0 of 4096 | 50.4 | 7258 |
| 192 x 256 | 2 x 2 | 288 | gathered | 0 of 4096 | 50.2 | 14449 |
| 192 x 256 | 2 x 2 | 288 | view | 0 of 4096 | 50.2 | 14448 |
| 128 x 512 | 1 x 2 | 288 | gathered | 0 of 2048 | 49.8 | 14331 |
| 128 x 512 | 1 x 2 | 288 | view | 0 of 2048 | 49.8 | 14329 |
| 320 x 64 | 4 x 2 | 144 | gathered | 0 of 8192 | 50.2 | 7231 |
| 320 x 64 | 4 x 2 | 144 | view | 0 of 8192 | 50.3 | 7238 |
