# Sourced by the run scripts: what the memory of this machine allows LuminAIR, whose memory grows with batch x inputs x outputs of
# every layer (about 4.6 GiB per million multiply-adds at tt-zkml's parameters: 29 GiB for 6.3 M).
#   MEM_GIB              the memory limit of the container (or of the machine)
#   LUMINAIR_MEM_KB      the address-space limit a LuminAIR run gets: above it the run is "out of memory" instead of the machine swapping
#   LUMINAIR_MAX_MACS    LuminAIR is not tried beyond this many multiply-adds (8 M on the 31 GiB machine of the first measurements)
# Each can be set from outside.
MEM_GIB=${MEM_GIB:-$(awk '$1 ~ /^[0-9]+$/ {printf "%d", $1 / 1073741824; ok = 1} END {if (!ok) exit 1}' /sys/fs/cgroup/memory.max 2>/dev/null || free -g | awk '/^Mem:/{print $2}')}
LUMINAIR_MEM_KB=${LUMINAIR_MEM_KB:-$(( MEM_GIB > 55 ? MEM_GIB * 9 / 10 * 1024 * 1024 : 50 * 1024 * 1024 ))}
LUMINAIR_MAX_MACS=${LUMINAIR_MAX_MACS:-$(( 8000000 * MEM_GIB / 31 ))}
