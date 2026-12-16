// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// What this machine has: the devices tt-metal sees, the mesh they form, and for every device its worker grid, L1 and DRAM.
// Usage: zkml_cards_probe
#include <cstdio>
#include <map>
#include <memory>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>

using namespace tt::tt_metal;

int main() {
    SetRootDir(ZKML_TT_METAL_HOME);
    std::printf("available devices %zu, PCIe devices %zu\n", GetNumAvailableDevices(), GetNumPCIeDevices());
    std::vector<int> ids;
    for (size_t i = 0; i < GetNumAvailableDevices(); i++) {
        ids.push_back(static_cast<int>(i));
    }
    auto meshes = distributed::MeshDevice::create_unit_meshes(ids);
    for (auto& [id, dev] : meshes) {
        const auto grid = dev->compute_with_storage_grid_size();
        std::printf(
            "device %d: worker grid %zu x %zu (%zu cores), L1 per core %u, DRAM channels %d, clock %d MHz\n", id, grid.x, grid.y,
            grid.x * grid.y, dev->l1_size_per_core(), dev->num_dram_channels(), dev->get_clock_rate_mhz());
    }
    for (auto& [id, dev] : meshes) {
        dev->close();
    }
    return 0;
}
