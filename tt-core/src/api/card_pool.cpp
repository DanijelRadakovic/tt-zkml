// SPDX-FileCopyrightText: © 2026 Danijel Radakovic
//
// SPDX-License-Identifier: MIT

#include "api/card_pool.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "api/card_protocol.hpp"

extern char** environ;

namespace zkml {

namespace {

using card::Msg;

bool read_all(int fd, void* p, size_t n) {
    auto* c = static_cast<char*>(p);
    while (n != 0) {
        const ssize_t r = ::read(fd, c, n);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            return false;
        }
        c += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}
bool write_all(int fd, const void* p, size_t n) {
    const auto* c = static_cast<const char*>(p);
    while (n != 0) {
        const ssize_t r = ::write(fd, c, n);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            return false;
        }
        c += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

// The worker's executable: $ZKML_CARD_WORKER, or the one built with this library.
std::string worker_path() {
    const char* env = std::getenv("ZKML_CARD_WORKER");
    return env != nullptr && *env != '\0' ? env : ZKML_CARD_WORKER_PATH;
}

// The environment of the worker of device `id`. A process that opens a device with tt-metal takes every chip of the machine (and their
// locks: a second process then waits until the first has ended), unless it is told to see one chip only: TT_VISIBLE_DEVICES, and, because
// tt-metal then no longer recognises the machine, the mesh descriptor of a single chip (TT_MESH_GRAPH_DESC_PATH; $ZKML_CARD_MESH_DESC names
// another one than the single Blackhole chip's). In the worker the chip is device 0.
std::vector<std::string> worker_environment(uint32_t id) {
    std::vector<std::string> env;
    for (char** e = environ; e != nullptr && *e != nullptr; e++) {
        const std::string v = *e;
        if (v.rfind("TT_VISIBLE_DEVICES=", 0) != 0 && v.rfind("TT_MESH_GRAPH_DESC_PATH=", 0) != 0) {
            env.push_back(v);
        }
    }
    const char* root = std::getenv("TT_METAL_RUNTIME_ROOT");
    const char* desc = std::getenv("ZKML_CARD_MESH_DESC");
    env.push_back("TT_VISIBLE_DEVICES=" + std::to_string(id));
    env.push_back(
        std::string("TT_MESH_GRAPH_DESC_PATH=") +
        (desc != nullptr && *desc != '\0'
             ? std::string(desc)
             : std::string(root != nullptr && *root != '\0' ? root : ZKML_TT_METAL_HOME) +
                   "/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto"));
    return env;
}

struct Worker {
    uint32_t device = 0;
    pid_t pid = -1;
    int to = -1, from = -1;  // the pipes: commands to the worker, replies from it
    int shm = -1;
    uint8_t* region = nullptr;
    size_t size = 0;
    bool busy = false;       // a forward pass was submitted and not waited for
    uint32_t batch = 0;      // of that pass

    // The region has at least `bytes` (it only grows; the worker maps it again when it is told the new size).
    void need(size_t bytes) {
        bytes = (bytes + 4095) & ~size_t{4095};
        if (bytes <= size) {
            return;
        }
        if (::ftruncate(shm, static_cast<off_t>(bytes)) != 0) {
            throw std::runtime_error("the shared memory of a card could not be grown to " + std::to_string(bytes) + " bytes");
        }
        if (region != nullptr) {
            ::munmap(region, size);
        }
        region = static_cast<uint8_t*>(::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0));
        if (region == MAP_FAILED) {
            region = nullptr;
            size = 0;
            throw std::runtime_error("the shared memory of a card could not be mapped");
        }
        size = bytes;
    }
    void send(uint32_t cmd, uint64_t b = 0) {
        Msg m;
        m.cmd = cmd;
        m.a = size;
        m.b = b;
        if (!write_all(to, &m, sizeof m)) {
            throw std::runtime_error("the worker of device " + std::to_string(device) + " is gone");
        }
    }
    uint64_t last_us = 0;  // what the worker spent on the command it answered last
    // `timeout_s` > 0: gives up after that many seconds without an answer (for the opening of the card: see CardPool's constructor)
    void receive(int timeout_s = 0) {
        if (timeout_s > 0) {
            pollfd p{from, POLLIN, 0};
            int rc;
            do {
                rc = ::poll(&p, 1, timeout_s * 1000);
            } while (rc < 0 && errno == EINTR);
            if (rc == 0) {
                throw std::runtime_error(
                    "the worker of device " + std::to_string(device) + " did not open its card in " + std::to_string(timeout_s) +
                    " s. A card belongs to one process: if this process (or another one) has opened a device, also one it has closed "
                    "again, the worker waits for its lock");
            }
        }
        Msg m;
        if (!read_all(from, &m, sizeof m)) {
            throw std::runtime_error("the worker of device " + std::to_string(device) + " ended without an answer");
        }
        last_us = m.b;
        if (m.status != 0) {
            std::string text(m.a, '\0');
            read_all(from, text.data(), text.size());
            throw std::runtime_error("device " + std::to_string(device) + ": " + text);
        }
    }
    bool stuck = false;  // it did not open its card: it is killed, not asked to end
    void stop() {
        if (pid > 0) {
            Msg m;
            m.cmd = card::quit;
            if (stuck || !write_all(to, &m, sizeof m)) {
                ::kill(pid, SIGKILL);
            }
        }
        if (to >= 0) {
            ::close(to);
        }
        if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
        }
        if (from >= 0) {
            ::close(from);
        }
        if (region != nullptr) {
            ::munmap(region, size);
        }
        if (shm >= 0) {
            ::close(shm);
        }
        pid = -1;
        to = from = shm = -1;
        region = nullptr;
    }
};

}  // namespace

struct CardPool::Impl {
    std::vector<LayerSpec> layers;
    DataType dtype = DataType::BFloat16;
    uint32_t activation_bits = 7;
    std::vector<uint32_t> widths;
    std::vector<Worker> workers;

    ~Impl() {
        for (auto& w : workers) {
            w.stop();
        }
    }
};

Trace TraceView::copy() const {
    Trace t;
    t.batch = batch;
    t.in_features = in_features;
    t.widths = widths;
    t.activation_bits = activation_bits;
    t.output.assign(output.begin(), output.end());
    t.output16.assign(output16.begin(), output16.end());
    t.scaler_x = scaler_x;
    t.scaler_w.assign(scaler_w.begin(), scaler_w.end());
    t.scaler_out.assign(scaler_out.begin(), scaler_out.end());
    t.output_exponent = output_exponent;
    for (const auto& a : acc) {
        t.acc.emplace_back(a.begin(), a.end());
    }
    return t;
}

CardPool::CardPool(std::vector<LayerSpec> layers, DataType dtype, std::vector<uint32_t> device_ids, uint32_t activation_bits)
    : impl_(std::make_unique<Impl>()) {
    if (layers.empty()) {
        throw std::invalid_argument("a model needs at least one layer");
    }
    if (activation_bits != 7 && activation_bits != 10) {
        throw std::invalid_argument("the activations have 7 or 10 bits");
    }
    if (device_ids.empty()) {
        for (uint32_t i = 0; i < Device::count(); i++) {
            device_ids.push_back(i);
        }
    }
    if (device_ids.empty()) {
        throw std::runtime_error("no Tenstorrent device found");
    }
    impl_->layers = std::move(layers);
    impl_->dtype = dtype;
    impl_->activation_bits = activation_bits;
    for (const auto& s : impl_->layers) {
        impl_->widths.push_back(s.out_features);
    }
    static std::atomic<uint32_t> serial{0};
    std::vector<std::string> names;  // of the shared memory, until every worker has opened its own
    const std::string exe = worker_path();
    // start every worker first (they open their cards at the same time, as far as tt-metal lets them), then collect "the card is open"
    for (const uint32_t id : device_ids) {
        Worker w;
        w.device = id;
        const std::string name = "/zkml-card-" + std::to_string(::getpid()) + "-" + std::to_string(serial.fetch_add(1)) + "-" + std::to_string(id);
        w.shm = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (w.shm < 0) {
            throw std::runtime_error("shared memory for device " + std::to_string(id) + " could not be created");
        }
        int cmd[2], rep[2];
        if (::pipe(cmd) != 0 || ::pipe(rep) != 0) {
            ::shm_unlink(name.c_str());
            throw std::runtime_error("pipes for a worker could not be created");
        }
        // the worker keeps its ends (cmd[0], rep[1]); ours must not leak into the workers started after this one
        ::fcntl(cmd[1], F_SETFD, FD_CLOEXEC);
        ::fcntl(rep[0], F_SETFD, FD_CLOEXEC);
        ::fcntl(w.shm, F_SETFD, FD_CLOEXEC);
        const std::string a1 = std::to_string(id), a3 = std::to_string(cmd[0]), a4 = std::to_string(rep[1]);
        char* argv[] = {
            const_cast<char*>(exe.c_str()), const_cast<char*>(a1.c_str()), const_cast<char*>(name.c_str()), const_cast<char*>(a3.c_str()),
            const_cast<char*>(a4.c_str()), nullptr};
        const std::vector<std::string> env = worker_environment(id);
        std::vector<char*> envp;
        for (const auto& e : env) {
            envp.push_back(const_cast<char*>(e.c_str()));
        }
        envp.push_back(nullptr);
        pid_t pid = -1;
        const int rc = ::posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv, envp.data());
        ::close(cmd[0]);
        ::close(rep[1]);
        w.to = cmd[1];
        w.from = rep[0];
        w.pid = rc == 0 ? pid : -1;
        impl_->workers.push_back(w);
        if (rc != 0) {
            ::shm_unlink(name.c_str());
            throw std::runtime_error("the worker '" + exe + "' could not be started (set ZKML_CARD_WORKER to its path)");
        }
        // the worker opens the shared memory by name as its first step; the name goes when it has answered (below)
        impl_->workers.back().need(4096);
        names.push_back(name);
    }
    // (opening four cards takes about 3 s; a worker that waits for the lock of a chip another process holds would wait for ever)
    const char* limit = std::getenv("ZKML_CARD_OPEN_TIMEOUT");
    const int open_timeout_s = limit != nullptr && std::atoi(limit) > 0 ? std::atoi(limit) : 120;
    for (size_t i = 0; i < impl_->workers.size(); i++) {
        try {
            impl_->workers[i].receive(open_timeout_s);
        } catch (...) {
            for (size_t k = i; k < impl_->workers.size(); k++) {
                impl_->workers[k].stuck = true;  // (the ones after it were not heard either)
            }
            for (const auto& n : names) {
                ::shm_unlink(n.c_str());
            }
            throw;
        }
    }
    for (const auto& n : names) {
        ::shm_unlink(n.c_str());  // both sides have it open: nothing is left in /dev/shm if a process dies
    }
    // the model on every card
    const size_t L = impl_->layers.size();
    for (auto& w : impl_->workers) {
        w.need(4 * (card::init_head + card::init_per_layer * L));
        uint32_t* p = reinterpret_cast<uint32_t*>(w.region);
        p[0] = static_cast<uint32_t>(L);
        p[1] = static_cast<uint32_t>(dtype);
        p[2] = activation_bits;
        for (size_t l = 0; l < L; l++) {
            const auto& s = impl_->layers[l];
            uint32_t* q = p + card::init_head + card::init_per_layer * l;
            q[0] = s.in_features;
            q[1] = s.out_features;
            q[2] = static_cast<uint32_t>(s.activation);
            std::memcpy(&q[3], &s.leaky_slope, 4);
            q[4] = s.bias ? 1 : 0;
            std::memcpy(&q[5], &s.skip_from, 4);
        }
        w.send(card::init);
    }
    for (auto& w : impl_->workers) {
        w.receive();
    }
}

CardPool::~CardPool() = default;

size_t CardPool::cards() const { return impl_->workers.size(); }
uint32_t CardPool::device_id(size_t card) const { return impl_->workers.at(card).device; }
const std::vector<LayerSpec>& CardPool::layers() const { return impl_->layers; }
uint32_t CardPool::activation_bits() const { return impl_->activation_bits; }

void CardPool::load_parameters(const std::vector<std::vector<float>>& weights, const std::vector<std::vector<float>>& biases) {
    if (weights.size() != impl_->layers.size()) {
        throw std::invalid_argument("load_parameters: one weight tensor per layer");
    }
    if (!biases.empty() && biases.size() != impl_->layers.size()) {
        throw std::invalid_argument("load_parameters: one bias per layer (empty for a layer without), or none");
    }
    size_t total = 0;
    for (size_t l = 0; l < weights.size(); l++) {
        const auto& s = impl_->layers[l];
        if (weights[l].size() != static_cast<size_t>(s.in_features) * s.out_features) {
            throw std::invalid_argument("load_parameters: layer " + std::to_string(l) + " has the wrong number of values");
        }
        total += weights[l].size();
        const size_t have = biases.empty() ? 0 : biases[l].size();
        if (have != (s.bias ? s.out_features : 0u)) {
            throw std::invalid_argument(
                "load_parameters: layer " + std::to_string(l) + (s.bias ? " needs a bias of out_features values" : " has no bias"));
        }
        total += have;
    }
    for (auto& w : impl_->workers) {
        if (w.busy) {
            throw std::logic_error("load_parameters: a forward pass is not finished");
        }
        w.need(total * 4);
        size_t at = 0;
        for (const auto& t : weights) {
            std::memcpy(w.region + at, t.data(), t.size() * 4);
            at += t.size() * 4;
        }
        for (const auto& t : biases) {
            std::memcpy(w.region + at, t.data(), t.size() * 4);
            at += t.size() * 4;
        }
        w.send(card::load);
    }
    for (auto& w : impl_->workers) {
        w.receive();
    }
}

void CardPool::submit(size_t card, std::span<const float> x, uint32_t batch) {
    auto& w = impl_->workers.at(card);
    if (w.busy) {
        throw std::logic_error("submit: the card has a forward pass that was not waited for");
    }
    const uint32_t in = impl_->layers.front().in_features;
    if (batch == 0 || batch % 32 != 0 || x.size() != static_cast<size_t>(batch) * in) {
        throw std::invalid_argument("submit: x must have batch * in_features values, batch a non-zero multiple of 32");
    }
    w.need(card::TraceLayout(batch, in, impl_->widths, impl_->activation_bits).end);
    std::memcpy(w.region, x.data(), x.size() * 4);
    w.send(card::forward, batch);
    w.busy = true;
    w.batch = batch;
}

TraceView CardPool::wait(size_t card) {
    auto& w = impl_->workers.at(card);
    if (!w.busy) {
        throw std::logic_error("wait: nothing was submitted to the card");
    }
    w.busy = false;
    w.receive();
    const uint32_t in = impl_->layers.front().in_features;
    const size_t L = impl_->widths.size();
    const card::TraceLayout at(w.batch, in, impl_->widths, impl_->activation_bits);
    TraceView t;
    t.batch = w.batch;
    t.in_features = in;
    t.widths = impl_->widths;
    t.worker_us = static_cast<double>(w.last_us);
    std::memcpy(&t.output_exponent, w.region + at.head, 4);
    std::memcpy(&t.scaler_x, w.region + at.head + 4, 4);
    t.scaler_w = {reinterpret_cast<const float*>(w.region + at.head + 8), L};
    t.scaler_out = {reinterpret_cast<const float*>(w.region + at.head + 8 + 4 * L), L};
    t.activation_bits = impl_->activation_bits;
    if (impl_->activation_bits == 10) {
        t.output16 = {reinterpret_cast<const uint16_t*>(w.region + at.output), static_cast<size_t>(w.batch) * impl_->widths.back()};
    } else {
        t.output = {w.region + at.output, static_cast<size_t>(w.batch) * impl_->widths.back()};
    }
    for (size_t l = 0; l < L; l++) {
        t.acc.emplace_back(reinterpret_cast<const uint32_t*>(w.region + at.acc[l]), static_cast<size_t>(w.batch) * impl_->widths[l]);
    }
    return t;
}

std::vector<TraceView> CardPool::forward(const std::vector<std::vector<float>>& inputs, uint32_t batch) {
    std::vector<TraceView> traces;
    const size_t n = impl_->workers.size();
    for (size_t first = 0; first < inputs.size(); first += n) {
        const size_t m = std::min(n, inputs.size() - first);
        for (size_t i = 0; i < m; i++) {
            submit(i, inputs[first + i], batch);
        }
        for (size_t i = 0; i < m; i++) {
            traces.push_back(wait(i));
        }
    }
    return traces;
}

}  // namespace zkml
