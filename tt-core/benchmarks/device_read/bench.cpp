// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

// How fast does the host get a DRAM buffer of the device (the accumulators of a forward pass: tens to hundreds of MiB)?
//
//   plain    enqueue_read_shards into ordinary memory: the dispatch core sends the pages through the completion queue, a
//            thread of tt-metal copies them out (what ConvModel::forward did)
//   pinned   the same call with the destination pinned and mapped to the NoC (experimental::PinnedMemory): the dispatch core
//            writes the pages into the host's memory itself
//   pieces   the pinned read as several calls of a part each (does the size of a call matter?)
//
//     zkml_device_read_bench [MiB ...]          (default: 2 48 372)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>

using namespace tt;
using namespace tt::tt_metal;

namespace {
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

struct Aligned {
    uint32_t* p = nullptr;
    explicit Aligned(size_t bytes) : p(static_cast<uint32_t*>(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096))) {}
    ~Aligned() { std::free(p); }
};
}  // namespace

int main(int argc, char** argv) {
    std::vector<size_t> sizes;
    for (int i = 1; i < argc; i++) {
        sizes.push_back(static_cast<size_t>(std::atoi(argv[i])));
    }
    if (sizes.empty()) {
        sizes = {2, 48, 372};
    }
    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    const auto params = experimental::GetMemoryPinningParameters(*dev);
    std::printf("pinning: max_pins %u, max_total_pin_size %llu MiB, can_map_to_noc %d, supports_read_only %d\n", params.max_pins,
                static_cast<unsigned long long>(params.max_total_pin_size >> 20), params.can_map_to_noc, params.supports_read_only);
    const distributed::MeshCoordinate coord = distributed::MeshCoordinate::zero_coordinate(dev->shape().dims());
    auto& cq = dev->mesh_command_queue();
    constexpr int passes = 9;
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    for (const size_t mib : sizes) {
        const size_t bytes = mib << 20, words = bytes / 4;
        const distributed::DeviceLocalBufferConfig local{.page_size = 4096, .buffer_type = BufferType::DRAM, .bottom_up = true};
        auto buffer = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = bytes}, local, dev.get());
        std::vector<uint32_t> src(words);
        for (size_t i = 0; i < words; i++) {
            src[i] = static_cast<uint32_t>(i * 2654435761u) ^ static_cast<uint32_t>(mib);
        }
        cq.enqueue_write_shards(buffer, {distributed::ShardDataTransfer{coord}.host_data(src.data()).region(BufferRegion(0, bytes))}, true);

        // plain
        std::vector<uint32_t> plain(words);
        std::vector<double> t_plain;
        for (int k = 0; k < passes; k++) {
            std::fill_n(plain.begin(), 16, 0u);
            const auto t = std::chrono::steady_clock::now();
            cq.enqueue_read_shards({distributed::ShardDataTransfer{coord}.host_data(plain.data()).region(BufferRegion(0, bytes))}, buffer, true);
            t_plain.push_back(ms_since(t));
        }
        const bool plain_ok = plain == src;
        std::printf("%4zu MiB  plain   %8.3f ms  %6.2f GiB/s  %s\n", mib, median(t_plain), mib / 1024.0 / (median(t_plain) / 1e3), plain_ok ? "same" : "DIFFERS");

        if (!params.can_map_to_noc) {
            continue;
        }
        // pinned
        auto mem = std::make_shared<Aligned>(bytes);
        std::memset(mem->p, 0, bytes);
        HostBuffer host(ttsl::Span<uint32_t>(mem->p, words), MemoryPin(mem));
        const auto t_pin = std::chrono::steady_clock::now();
        std::shared_ptr<experimental::PinnedMemory> pinned =
            experimental::PinnedMemory::Create(*dev, distributed::MeshCoordinateRangeSet(distributed::MeshCoordinateRange(coord, coord)), host, /*map_to_noc=*/true);
        const double pin_ms = ms_since(t_pin);
        std::printf("          pinning the memory: %.3f ms, usable from the NoC: %d\n", pin_ms, pinned->usable_from_noc(dev->get_devices().front()->id()));
        for (const size_t pieces : {size_t{1}, size_t{4}, size_t{16}}) {
            std::vector<double> t_pinned;
            for (int k = 0; k < passes; k++) {
                std::memset(mem->p, 0, 64);
                const auto t = std::chrono::steady_clock::now();
                for (size_t i = 0; i < pieces; i++) {
                    const size_t from = bytes / 4096 * i / pieces * 4096, to = bytes / 4096 * (i + 1) / pieces * 4096;
                    auto transfer = distributed::ShardDataTransfer{coord}.host_data(reinterpret_cast<uint8_t*>(mem->p) + from).region(BufferRegion(from, to - from));
                    experimental::ShardDataTransferSetPinnedMemory(transfer, pinned);
                    cq.enqueue_read_shards({transfer}, buffer, i + 1 == pieces);
                }
                t_pinned.push_back(ms_since(t));
            }
            const bool ok = std::memcmp(mem->p, src.data(), bytes) == 0;
            std::printf("%4zu MiB  pinned, %2zu call(s) %8.3f ms  %6.2f GiB/s  %s\n", mib, pieces, median(t_pinned), mib / 1024.0 / (median(t_pinned) / 1e3), ok ? "same" : "DIFFERS");
        }
        pinned.reset();
    }
    dev->close();
    return 0;
}
