#!/usr/bin/env bash
# Proves each layer with the randomized check and, where it fits the machine, as tt-zkml does today. One process per run (peak memory).
# Output: results.txt, a line per run:
#   RESULT|variant|layer|products|matmul rows|cells|prove s|peak GiB|proof MiB|verify s|verdict
cd "$(dirname "$0")"
export PATH=$HOME/.cargo/bin:$PATH
cargo build --release 2>&1 | tail -1
B=target/release/randomized-matmul-bench
: > results.txt
run() { echo "== $*"; "$B" "$@" 2>&1 | tail -1 | tee -a results.txt; }
# variant(s)  layer
run rand dense 1 16384 4096;   run base dense 1 16384 4096      # the largest weight tensor of the float commitment, batch 1
run rand dense 16 4096 4096;   run base dense 16 4096 4096
run rand dense 64 4096 4096                                      # (the baseline would have 4 times the cells of batch 16)
run rand conv 56 56 64 64;     run base conv 56 56 64 64        # a VGG convolution at a quarter of the side
run rand conv 14 14 512 512;   run base conv 14 14 512 512      # VGG16 conv5: 512 -> 512 on 14 x 14
run rand conv 224 224 64 64                                      # VGG16 conv1_2 at full size (baseline: 14.5 G cells)
run rand conv 112 112 128 128                                    # VGG16 conv2_2
run rand conv 56 56 256 256                                      # VGG16 conv3_2
run rand conv 28 28 512 512                                      # VGG16 conv4_2
run rand dense 1 25088 4096                                      # VGG16 fc1
