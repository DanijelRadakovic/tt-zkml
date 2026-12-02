
### x = 32 x 64, 64 x 64 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.3 M | 77 / 75 | 408 / 301 | 946 / 711 | 1552 / 1250 | 13 / 13 | 210 / 186 | 281 / 189 | 529 / 392 | 122 | AVX2 1 (13) | 9.3x slower | 5.8x |
| 8 | 1.0 M | 396 / 278 | 1520 / 1101 | 2983 / 2088 | 2732 / 2065 | 48 / 48 | 701 / 408 | 189 / 171 | 796 / 696 | 121 | AVX2 1 (48) | 2.5x slower | 8.2x |
| 32 | 4.2 M | 1109 / 1085 | 4101 / 3690 | 7305 / 4336 | 9413 / 6236 | 190 / 188 | 1509 / 1415 | 2374 / 1886 | 8430 / 2196 | 199 | AVX2 1 (188) | 1.1x slower | 5.8x |

### x = 32 x 128, 128 x 128 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 M | 256 / 253 | 624 / 456 | 1458 / 871 | 2096 / 1539 | 39 / 39 | 167 / 155 | 204 / 179 | 442 / 326 | 116 | AVX2 1 (39) | 3.0x slower | 6.5x |
| 8 | 4.2 M | 957 / 943 | 3222 / 2696 | 3446 / 3249 | 6097 / 3721 | 161 / 156 | 419 / 392 | 995 / 515 | 1064 / 816 | 120 | AVX2 1 (156) | 1.3x faster | 6.0x |
| 32 | 16.8 M | 3854 / 3766 | 10286 / 9814 | 10495 / 10152 | 16569 / 15614 | 645 / 634 | 1235 / 1215 | 2911 / 2681 | 4208 / 1869 | 313 | AVX2 1 (634) | 2.0x faster | 6.0x |

### x = 32 x 256, 256 x 256 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4.2 M | 980 / 961 | 882 / 543 | 1453 / 1306 | 5800 / 2016 | 152 / 150 | 216 / 207 | 535 / 269 | 646 / 330 | 121 | AVX2 1 (150) | 1.2x faster | 6.5x |
| 8 | 16.8 M | 3835 / 3711 | 3061 / 2680 | 5052 / 4839 | 9421 / 8993 | 615 / 595 | 837 / 566 | 1002 / 960 | 1454 / 1327 | 228 | AVX2 6 (566) | 2.5x faster | 6.2x |
| 32 | 67.1 M | 14843 / 14630 | 10476 / 8544 | 20265 / 19748 | 36515 / 32476 | 2461 / 2372 | 1577 / 1509 | 3293 / 2527 | 3364 / 2498 | 734 | AVX2 6 (1509) | 2.1x faster | 6.0x |

### x = 32 x 512, 512 x 512 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 16.8 M | 3853 / 3705 | 1034 / 970 | 1473 / 1152 | 2681 / 2212 | 635 / 615 | 284 / 267 | 215 / 205 | 399 / 356 | 241 | AVX2 12 (205) | 1.2x slower | 6.1x |
| 8 | 67.1 M | 14747 / 14336 | 3914 / 3721 | 5176 / 4676 | 15167 / 11932 | 2527 / 2458 | 1132 / 1115 | 847 / 812 | 4101 / 1565 | 618 | AVX2 12 (812) | 1.3x faster | 5.8x |
| 32 | 268.4 M | 59163 / 57525 | 14696 / 14198 | 18697 / 17557 | 44001 / 41164 | 11128 / 10805 | 5083 / 4908 | 3629 / 3509 | 4686 / 4094 | 2283 | AVX2 12 (3509) | 1.5x faster | 5.3x |

### x = 128 x 64, 64 x 64 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 M | 206 / 201 | 621 / 454 | 715 / 558 | 1658 / 1321 | 36 / 36 | 199 / 184 | 296 / 278 | 573 / 478 | 90 | AVX2 1 (36) | 2.5x slower | 5.7x |
| 8 | 4.2 M | 771 / 761 | 1220 / 1184 | 2777 / 2623 | 4031 / 3687 | 142 / 136 | 690 / 473 | 299 / 280 | 1287 / 1161 | 133 | AVX2 1 (136) | 1.0x faster | 5.4x |
| 32 | 16.8 M | 2967 / 2900 | 4658 / 4581 | 7605 / 4170 | 10403 / 6568 | 576 / 553 | 749 / 699 | 1669 / 1596 | 2898 / 2514 | 271 | AVX2 1 (553) | 2.0x faster | 5.1x |

### x = 128 x 128, 128 x 128 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4.2 M | 638 / 626 | 668 / 627 | 2163 / 912 | 1153 / 1060 | 122 / 121 | 114 / 107 | 399 / 239 | 614 / 349 | 112 | AVX2 6 (107) | 1.0x slower | 5.2x |
| 8 | 16.8 M | 2569 / 2533 | 3047 / 2564 | 5762 / 2698 | 4991 / 4688 | 482 / 471 | 416 / 405 | 784 / 759 | 810 / 745 | 198 | AVX2 6 (405) | 2.0x faster | 5.3x |
| 32 | 67.1 M | 9919 / 9477 | 11485 / 10965 | 12499 / 12208 | 16491 / 14797 | 1924 / 1859 | 1062 / 1046 | 2451 / 2368 | 3033 / 1964 | 485 | AVX2 6 (1046) | 2.2x faster | 5.2x |

### x = 128 x 256, 256 x 256 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 16.8 M | 2371 / 2294 | 1116 / 1052 | 1749 / 1259 | 2416 / 1942 | 469 / 461 | 285 / 280 | 573 / 543 | 969 / 528 | 163 | AVX2 6 (280) | 1.7x faster | 5.1x |
| 8 | 67.1 M | 9099 / 8847 | 4134 / 2751 | 5790 / 5557 | 10200 / 8778 | 1846 / 1802 | 777 / 723 | 1279 / 1248 | 1244 / 1184 | 383 | AVX2 6 (723) | 1.9x faster | 4.9x |
| 32 | 268.4 M | 35982 / 34935 | 11374 / 10892 | 22494 / 21387 | 31152 / 26904 | 7530 / 7305 | 2763 / 2735 | 2168 / 2135 | 6250 / 3408 | 1240 | AVX2 12 (2135) | 1.7x faster | 4.8x |

### x = 128 x 512, 512 x 512 layers (network time in us, CPU cells are median / minimum; C++ = scalar reference, AVX2 = hand-written SIMD; the number is the thread count)

| L | MACs | C++ 1 | C++ 6 | C++ 12 | C++ 24 | AVX2 1 | AVX2 6 | AVX2 12 | AVX2 24 | device bf16 | best CPU (minimum) | device vs best CPU minimum | AVX2 1 thread vs C++ 1 thread |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 67.1 M | 8499 / 8286 | 1942 / 1849 | 2758 / 2290 | 4460 / 2528 | 1804 / 1751 | 599 / 578 | 1007 / 915 | 1466 / 1310 | 333 | AVX2 6 (578) | 1.7x faster | 4.7x |
| 8 | 268.4 M | 33567 / 33233 | 7516 / 7312 | 11615 / 5990 | 16164 / 11625 | 7346 / 7061 | 2418 / 2348 | 4502 / 2038 | 5662 / 3829 | 1059 | AVX2 12 (2038) | 1.9x faster | 4.6x |
| 32 | 1073.7 M | 134325 / 132006 | 30862 / 27302 | 24836 / 23283 | 57946 / 43868 | 29355 / 28930 | 9957 / 9364 | 6171 / 6035 | 10560 / 6744 | 3929 | AVX2 12 (6035) | 1.5x faster | 4.6x |
