#include "deform_cuda.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using deform::Compact;
using deform::Queries;
using deform::Solver;
using Count = e1_u64;
using Clock = std::chrono::steady_clock;

namespace {

const char* solver_name(Solver solver) {
    switch (solver) {
        case Solver::indexed: return "indexed";
        case Solver::scalar_pivot: return "scalar";
        case Solver::strong_specialized: return "specialized";
    }
    throw std::runtime_error("invalid solver");
}

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

auto milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

enum class Memory { host, pinned, device };

template<class T>
class Buffer {
public:
    Buffer(Count count, Memory memory) : memory_(memory) {
        if (count == 0) return;
        if (memory == Memory::host) data = new T[count];
        else if (memory == Memory::pinned) check(cudaMallocHost(reinterpret_cast<void**>(&data), count * sizeof(T)));
        else check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    ~Buffer() {
        if (!data) return;
        if (memory_ == Memory::host) delete[] data;
        else if (memory_ == Memory::pinned) cudaFreeHost(data);
        else cudaFree(data);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data{};
private:
    Memory memory_;
};

template<class T>
void transfer(T* target, const T* source, Count count, cudaMemcpyKind kind, cudaStream_t stream) {
    if (count) check(cudaMemcpyAsync(target, source, count * sizeof(T), kind, stream));
}

template<class View>
class Outputs {
    static constexpr bool full = std::is_same_v<View, E1Output>;
public:
    Outputs(Count n, Memory memory) : doubles(n * (full ? 13 : 1), memory),
        masks(n * (full ? 4 : 2), memory), ints(n * (full ? 2 : 0), memory), count(n) {}

    View view() const {
        auto d = doubles.data;
        auto m = masks.data;
        auto u = ints.data;
        if constexpr (full) {
            return {d, d+count, d+2*count, d+3*count, d+4*count, d+5*count,
                    d+6*count, d+7*count, d+8*count, d+9*count, d+10*count, d+11*count, d+12*count,
                    m, m+count, m+2*count, reinterpret_cast<e1_i8*>(m+3*count), u, u+count};
        } else {
            return {d, m, reinterpret_cast<e1_i8*>(m+count)};
        }
    }

    void download(const Outputs& dev, cudaStream_t stream) {
        transfer(doubles.data, dev.doubles.data, count * (full ? 13 : 1), cudaMemcpyDeviceToHost, stream);
        transfer(masks.data, dev.masks.data, count * (full ? 4 : 2), cudaMemcpyDeviceToHost, stream);
        transfer(ints.data, dev.ints.data, count * (full ? 2 : 0), cudaMemcpyDeviceToHost, stream);
    }

    static constexpr Count bytes_per_point = full ? 116 : 10;
private:
    Buffer<double> doubles;
    Buffer<e1_u8> masks;
    Buffer<e1_u32> ints;
    Count count;
};

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&id, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(id); }
    void sync() const { check(cudaStreamSynchronize(id)); }
    cudaStream_t id{};
};

class Event {
public:
    Event() { check(cudaEventCreate(&id)); }
    ~Event() { cudaEventDestroy(id); }
    void record(const Stream& stream) { check(cudaEventRecord(id, stream.id)); }
    double since(const Event& start) const {
        float ms{};
        check(cudaEventElapsedTime(&ms, start.id, id));
        return ms;
    }
private:
    cudaEvent_t id{};
};

struct Part {
    double holes[12]{};
    E1Model host{}, dev{};
    Buffer<double> device_holes{12, Memory::device};
    Part(unsigned map, double radius, const Stream& stream) {
        e1_default_model(map, radius, &host, holes);
        dev = host;
        dev.holes = device_holes.data;
        transfer(device_holes.data, holes, 12, cudaMemcpyHostToDevice, stream.id);
        stream.sync();
    }
};

Queries plane_grid(unsigned n) {
    Queries q;
    q.count = Count(n + 1) * (n + 1);
    q.n = n;
    q.plane = {{0, 0, 0.52}, {1, 0, 0}, {0, 1, 0}};
    q.window = {{-0.125, -0.125}, {1.125, 1.125}};
    return q;
}

class Points {
public:
    explicit Points(Count count) : host_(3 * count, Memory::pinned),
        device_(3 * count, Memory::device) {
        host.count = dev.count = count;
        if (!count) return;
        host.x = host_.data; host.y = host_.data+count; host.z = host_.data+2*count;
        dev.x = device_.data; dev.y = device_.data+count; dev.z = device_.data+2*count;
    }
    void fill_random() {
        // Fixed LCG and an explicit 53-bit mapping for cross-toolchain input reproducibility.
        Count seed = 0x86511217;
        for (Count i = 0; i < 3 * host.count; ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            host_.data[i] = -0.125 + 1.25 * double(seed >> 11) * 0x1p-53;
        }
    }
    void upload(const Stream& stream) {
        transfer(device_.data, host_.data, 3 * host.count, cudaMemcpyHostToDevice, stream.id);
    }
    void order_by_cell() {
        // 16 bins per axis in the benchmark's fixed [-1/8, 9/8] domain.
        constexpr unsigned bins = 16;
        std::array<Count, bins * bins * bins> offsets{};
        std::vector<unsigned> key(host.count);
        std::vector<double> ordered(3 * host.count);
        for (Count i = 0; i < host.count; ++i) {
            for (int k = 0; k < 3; ++k) {
                const auto bin = static_cast<unsigned>((axis(k)[i] + 0.125) * (bins / 1.25));
                key[i] = key[i] * bins + std::min(bin, bins - 1);
            }
            ++offsets[key[i]];
        }
        Count offset = 0;
        for (auto& end : offsets) {
            const auto count = end;
            end = offset;
            offset += count;
        }
        for (Count i = 0; i < host.count; ++i) {
            const auto position = offsets[key[i]]++;
            for (int k = 0; k < 3; ++k) ordered[k * host.count + position] = axis(k)[i];
        }
        std::copy(ordered.begin(), ordered.end(), host_.data);
    }
    double* axis(int k) { return host_.data + k * host.count; }
    Queries host, dev;
private:
    Buffer<double> host_, device_;
};

// Reuse workers between measurements. Contiguous ranges preserve output locality.
class CpuTeam {
public:
    explicit CpuTeam(unsigned count) {
        require(count > 0, "CPU worker count must be positive");
        for (unsigned i = 0; i < count; ++i) {
            workers.emplace_back([this, i, count] {
                unsigned seen = 0;
                std::unique_lock lock(mutex);
                for (;;) {
                    changed.wait(lock, [&] { return stopped || generation != seen; });
                    if (stopped) return;
                    seen = generation;
                    const Count begin = size * i / count;
                    const Count end = size * (i + 1) / count;
                    lock.unlock();
                    task(begin, end);
                    lock.lock();
                    if (--remaining == 0) done.notify_one();
                }
            });
        }
    }
    ~CpuTeam() {
        {
            std::lock_guard lock(mutex);
            stopped = true;
        }
        changed.notify_all();
        for (auto& worker : workers) worker.join();
    }
    void run(Count n, std::function<void(Count, Count)> operation) {
        std::unique_lock lock(mutex);
        size = n;
        task = std::move(operation);
        remaining = static_cast<unsigned>(workers.size());
        ++generation;
        changed.notify_all();
        done.wait(lock, [&] { return remaining == 0; });
    }
private:
    std::mutex mutex;
    std::condition_variable changed, done;
    Count size{};
    std::function<void(Count, Count)> task;
    unsigned generation{}, remaining{};
    bool stopped{};
    std::vector<std::thread> workers;
};

struct Agreement {
    double field{}, source{}, residual{}, guard{}, max_residual{};
    Count points{}, raw_sign{}, guarded_sign{}, status{}, reason{}, iterations{}, nonfinite{};

    void lane(double x, double y, double& largest) {
        if (std::isfinite(x) && std::isfinite(y)) largest = std::max(largest, std::abs(x-y));
        else if (!(x == y || (std::isnan(x) && std::isnan(y)))) ++nonfinite;
    }

    void add(E1Output cpu, E1Output gpu, Count n) {
        points += n;
        for (Count i = 0; i < n; ++i) {
            lane(cpu.value[i], gpu.value[i], field);
            lane(cpu.source_x[i], gpu.source_x[i], source);
            lane(cpu.source_y[i], gpu.source_y[i], source);
            lane(cpu.source_z[i], gpu.source_z[i], source);
            lane(cpu.residual_x[i], gpu.residual_x[i], residual);
            lane(cpu.residual_y[i], gpu.residual_y[i], residual);
            lane(cpu.residual_z[i], gpu.residual_z[i], residual);
            lane(cpu.residual_inf[i], gpu.residual_inf[i], residual);
            lane(cpu.guarded_inverse_error[i], gpu.guarded_inverse_error[i], guard);
            lane(cpu.guarded_field_error[i], gpu.guarded_field_error[i], guard);
            if (gpu.numeric_status[i] == E1_OK) max_residual = std::max(max_residual, gpu.residual_inf[i]);
            raw_sign += (cpu.value[i] < 0) != (gpu.value[i] < 0);
            guarded_sign += cpu.guarded_sign[i] != gpu.guarded_sign[i];
            status += cpu.numeric_status[i] != gpu.numeric_status[i];
            reason += cpu.failure_reason[i] != gpu.failure_reason[i];
            iterations += cpu.iterations[i] != gpu.iterations[i] ||
                          cpu.fixedpoint_fallbacks[i] != gpu.fixedpoint_fallbacks[i];
            require(gpu.qualification[i] == 0 && gpu.field_lower[i] == -INFINITY &&
                    gpu.field_upper[i] == INFINITY && gpu.inverse_error_inf[i] == INFINITY,
                    "invalid interval sentinels");
        }
    }

    void print(const std::string& name) const {
        std::cout << name << " points=" << points << " max_field_delta=" << field
                  << " max_source_delta=" << source << " max_residual_delta=" << residual
                  << " max_guard_delta=" << guard << " max_valid_gpu_residual=" << max_residual
                  << " raw_sign_mismatch=" << raw_sign << " guarded_sign_mismatch=" << guarded_sign
                  << " status_mismatch=" << status << " reason_mismatch=" << reason
                  << " iteration_or_fallback_mismatch=" << iterations
                  << " nonfinite_mismatch=" << nonfinite << '\n';
        require(field <= 3e-13 && source <= 3e-13 && residual <= 3e-13 && guard <= 1e-11 &&
                    raw_sign == 0 && guarded_sign == 0 && status == 0 && reason == 0 && nonfinite == 0,
                "CPU/CUDA parity gate failed");
    }
};

int e1_baseline(const Part& part, const E1Options& options, const Queries& q, E1Output out) {
    if (q.n) return e1_evaluate_nodes(&part.host, &options, &q.plane, &q.window, q.n,
                                      q.ids, q.count, q.force_failure, &out);
    return e1_evaluate_xyz(&part.host, &options, q.count, q.x, q.y, q.z, q.force_failure, &out);
}

void compare(const Part& part, const E1Options& options, const Queries& host, const Queries& dev,
             const Stream& stream, const std::string& name, bool both = true) {
    require(deform::valid_request(part.host, options, host), "invalid parity request");
    Outputs<E1Output> cpu(host.count, Memory::host);
    Outputs<E1Output> output(host.count, Memory::device);
    Outputs<E1Output> result(host.count, Memory::pinned);
    require(e1_baseline(part, options, host, cpu.view()) == 0, "E1 rejected parity input");
    Outputs<Compact> compact_device(host.count, Memory::device);
    Outputs<Compact> compact_host(host.count, Memory::pinned);
    for (auto solver : {Solver::strong_specialized, Solver::scalar_pivot, Solver::indexed}) {
        check(deform::launch(part.dev, options, dev, output.view(), stream.id, 128, solver));
        result.download(output, stream.id);
        check(deform::launch(part.dev, options, dev, compact_device.view(), stream.id, 128, solver));
        compact_host.download(compact_device, stream.id);
        stream.sync();
        auto compact = compact_host.view();
        auto full = result.view();
        for (Count i = 0; i < host.count; ++i) {
            require((compact.value[i] == full.value[i] ||
                        (std::isnan(compact.value[i]) && std::isnan(full.value[i]))) &&
                        compact.status[i] == full.numeric_status[i] &&
                        compact.guarded_sign[i] == full.guarded_sign[i],
                    "compact and full outputs disagree");
        }
        Agreement agreement;
        agreement.add(cpu.view(), result.view(), host.count);
        agreement.print(name + "/" + solver_name(solver));
        if (!both) break;
    }
}

void parity(const Stream& stream, bool dense) {
    E1Options options{};
    e1_default_options(&options);
    check(deform::launch(E1Model{}, options, Queries{}, Compact{}, stream.id));
    Part strong(3, 1./64, stream);
    auto invalid = plane_grid(64);
    invalid.plane.u[0] = 2;
    require(!deform::valid_request(strong.host, options, invalid), "invalid plane accepted");
    invalid = plane_grid(100);
    require(!deform::valid_request(strong.host, options, invalid), "invalid grid accepted");
    auto invalid_options = options;
    invalid_options.field_tolerance = 1;
    require(!deform::valid_request(strong.host, invalid_options, plane_grid(64)), "invalid tolerance accepted");
    constexpr Count n = 65537;
    Points points(n);
    Buffer<e1_u8> forced(n, Memory::pinned), forced_dev(n, Memory::device);
    points.host.force_failure = forced.data;
    points.dev.force_failure = forced_dev.data;
    std::fill_n(forced.data, n, e1_u8(0));
    forced.data[2] = 1;
    transfer(forced_dev.data, forced.data, n, cudaMemcpyHostToDevice, stream.id);
    const double knots[] = {-.125, 0, 1./16, .25, .5, .75, 15./16, 1, 1.125};
    constexpr Count probes = 9*9*9*3;
    std::vector<double> x(probes), y(probes), z(probes), jacobian(9*probes);
    Count i{};
    for (double a : knots) for (double b : knots) for (double c : knots) {
        for (double d : {-0x1p-38, 0., 0x1p-38}) {
            x[i]=a+d; y[i]=b+d; z[i]=c+d; ++i;
        }
    }
    for (unsigned map = 0; map <= 4; ++map) {
        Part part(map, 1./64, stream);
        points.fill_random();
        if (map <= 3) require(e1_forward_batch(map, probes, x.data(), y.data(), z.data(),
                points.axis(0), points.axis(1), points.axis(2), jacobian.data()) == 0, "forward probes failed");
        points.axis(0)[0] = std::numeric_limits<double>::quiet_NaN();
        points.axis(1)[1] = INFINITY;
        points.upload(stream);
        compare(part, options, points.host, points.dev, stream, "xyz_map_" + std::to_string(map));
    }
    options.max_iterations = 0;
    compare(strong, options, points.host, points.dev, stream, "zero_iterations");
    e1_default_options(&options);
    options.line_search_steps = 0;
    compare(strong, options, points.host, points.dev, stream, "fixed_point_control");
    e1_default_options(&options);
    options.field_tolerance = 1e-15;
    compare(strong, options, points.host, points.dev, stream, "field_tolerance_control");
    e1_default_options(&options);

    auto q = plane_grid(1048576);
    const Count ids[] = {0, 1048576, 1048577, 0x100000000ULL, 4, 4, q.count-1, q.count, ~Count(0)};
    Buffer<Count> ids_dev(std::size(ids), Memory::device);
    transfer(ids_dev.data, ids, std::size(ids), cudaMemcpyHostToDevice, stream.id);
    q.count = std::size(ids);
    q.ids = ids;
    auto gpu = q;
    gpu.ids = ids_dev.data;
    compare(strong, options, q, gpu, stream, "selected_ids_including_64bit_and_invalid");
    for (double radius : {1./64, 1./256}) {
        Part part(3, radius, stream);
        for (unsigned cells : {512, 1024, 2048}) {
            if (!dense && cells != 512) continue;
            auto grid = plane_grid(cells);
            compare(part, options, grid, grid, stream,
                    std::string(radius == 1./64 ? "dense_four_" : "dense_small_") + std::to_string(cells), false);
        }
    }
}

struct GpuTime { double h2d, kernel, d2h, wall; };

template<class Out>
GpuTime time_gpu(const Part& part, const E1Options& options, const Queries& q,
                 Points& points, Outputs<Out>& dev, Outputs<Out>& result,
                 const Stream& stream, std::array<Event, 4>& events, Solver solver, int block) {
    const auto begin = Clock::now();
    events[0].record(stream);
    if (!q.n) points.upload(stream);
    events[1].record(stream);
    check(deform::launch(part.dev, options, q, dev.view(), stream.id, block, solver));
    events[2].record(stream);
    result.download(dev, stream.id);
    events[3].record(stream);
    stream.sync();
    auto wall = milliseconds(begin);
    return {q.n ? 0. : events[1].since(events[0]), events[2].since(events[1]),
            events[3].since(events[2]), wall};
}

template<class Out>
void benchmark_case(std::ostream& csv, const std::string& name, unsigned cells, unsigned threads,
                    bool xyz, double radius, const Stream& stream, CpuTeam& workers) {
    constexpr bool full = std::is_same_v<Out, E1Output>;
    auto host = plane_grid(cells), gpu = host;
    Points points(xyz ? host.count : 0);
    if (xyz) {
        points.fill_random();
        host = points.host;
        gpu = points.dev;
    }
    E1Options options{};
    e1_default_options(&options);
    Part part(3, radius, stream);
    require(deform::valid_request(part.host, options, host), "invalid benchmark request");
    Outputs<Out> device(gpu.count, Memory::device);
    Outputs<Out> result(gpu.count, Memory::pinned);
    Outputs<Out> cpu(host.count, Memory::host);
    std::array<Event, 4> events;
    auto row = [&](int rep, const std::string& method, unsigned worker_count, const GpuTime& t) {
        if (rep < 0) return;
        csv << name << ',' << cells << ',' << host.count << ',' << (full ? "full" : "compact")
            << ',' << method << ',' << worker_count << ',' << rep << ','
            << (!worker_count && xyz ? 24 : 0) << ',' << (!worker_count ? Outputs<Out>::bytes_per_point : 0)
            << ',' << t.h2d << ',' << t.kernel << ',' << t.d2h << ',' << t.wall << '\n';
    };
    std::cout << "benchmark " << name << ' ' << cells << ' ' << (full ? "full" : "compact") << std::endl;
    for (int rep = -3; rep < 7; ++rep) {
        auto single = [&] {
            auto start = Clock::now();
            if constexpr (full) require(e1_baseline(part, options, host, cpu.view()) == 0, "E1 batch failed");
            else deform::cpu_range(part.host, options, host, cpu.view(), 0, host.count);
            row(rep, full ? "e1_native" : "e1_compact", 1, {0, 0, 0, milliseconds(start)});
        };
        auto parallel = [&] {
            auto start = Clock::now();
            workers.run(host.count, [&](Count begin, Count end) {
                deform::cpu_range(part.host, options, host, cpu.view(), begin, end);
            });
            row(rep, full ? "e1_parallel" : "e1_compact", threads, {0, 0, 0, milliseconds(start)});
        };
        auto cuda = [&] {
            auto times = time_gpu(part, options, gpu, points, device, result, stream, events,
                                  Solver::strong_specialized, 128);
            row(rep, "cuda", 0, times);
        };
        if (rep % 2 == 0) { single(); parallel(); cuda(); }
        else { cuda(); parallel(); single(); }
    }
    csv.flush();
    const auto cpu_out = cpu.view(), gpu_out = result.view();
    const auto index = host.count / 2;
    require(std::abs(cpu_out.value[index] - gpu_out.value[index]) < 3e-13, "benchmark verification failed");
}

void benchmark(const Stream& stream, const char* path, unsigned threads) {
    std::ofstream csv(path);
    require(bool(csv), "cannot open benchmark CSV");
    csv << std::setprecision(10)
        << "workload,cells,points,output,method,threads,rep,h2d_bytes_per_point,d2h_bytes_per_point,"
           "h2d_ms,kernel_ms,d2h_ms,wall_ms\n";
    CpuTeam workers(threads);
    for (unsigned cells : {64, 512, 1024, 2048}) {
        benchmark_case<Compact>(csv, "dense_four", cells, threads, false, 1./64, stream, workers);
        benchmark_case<Compact>(csv, "dense_small", cells, threads, false, 1./256, stream, workers);
        benchmark_case<Compact>(csv, "scattered_xyz", cells, threads, true, 1./64, stream, workers);
        if (cells >= 512) benchmark_case<E1Output>(csv, "dense_four", cells, threads, false, 1./64, stream, workers);
    }
}

void tune(const Stream& stream, const char* path) {
    std::ofstream csv(path);
    require(bool(csv), "cannot open tuning CSV");
    csv << "workload,solver,block,rep,kernel_ms,registers,local_bytes,resident_blocks\n";
    std::cout << "workload,points,mean_newton_iterations,warp_iteration_lane_fraction,"
                 "points_with_fallbacks,one_time_order_ms\n";
    for (const std::string name : {"dense_four", "scattered_xyz", "ordered_xyz"}) {
        auto request = plane_grid(1024);
        const bool xyz = name != "dense_four";
        double order_ms = 0;
        Points points(xyz ? request.count : 0);
        if (xyz) {
            points.fill_random();
            if (name == "ordered_xyz") {
                const auto start = Clock::now();
                points.order_by_cell();
                order_ms = milliseconds(start);
            }
            points.upload(stream);
            request = points.dev;
        }
        E1Options options{};
        e1_default_options(&options);
        Part part(3, 1./64, stream);
        Outputs<Compact> device(request.count, Memory::device);
        Event start, stop;
        for (Solver solver : {Solver::indexed, Solver::scalar_pivot, Solver::strong_specialized}) {
            for (int block : {64, 128, 256, 512}) {
                auto stats = deform::kernel_stats(solver, true, block);
                for (int rep = -3; rep < 11; ++rep) {
                    start.record(stream);
                    check(deform::launch(part.dev, options, request, device.view(), stream.id, block, solver));
                    stop.record(stream);
                    stream.sync();
                    if (rep >= 0) csv << name << ',' << solver_name(solver)
                        << ',' << block << ',' << rep << ',' << stop.since(start) << ','
                        << stats.registers << ',' << stats.local_bytes << ',' << stats.resident_blocks << '\n';
                }
            }
        }
        Outputs<E1Output> full(request.count, Memory::device), host(request.count, Memory::pinned);
        check(deform::launch(part.dev, options, request, full.view(), stream.id));
        host.download(full, stream.id);
        stream.sync();
        auto out = host.view();
        Count iterations = 0, scheduled_lanes = 0, fallbacks = 0;
        for (Count warp = 0; warp < request.count; warp += 32) {
            e1_u32 max_iterations = 0;
            for (Count i = warp; i < std::min(warp + 32, request.count); ++i) {
                iterations += out.iterations[i];
                max_iterations = std::max(max_iterations, out.iterations[i]);
                fallbacks += out.fixedpoint_fallbacks[i] != 0;
            }
            scheduled_lanes += max_iterations * 32;
        }
        std::cout << name << ',' << request.count << ',' << double(iterations) / request.count << ','
                  << double(iterations) / scheduled_lanes << ',' << fallbacks << ',' << order_ms << '\n';
    }
}

void profile(const Stream& stream, Solver solver, bool xyz, int block) {
    auto request = plane_grid(1024);
    Points points(xyz ? request.count : 0);
    if (xyz) {
        points.fill_random();
        points.upload(stream);
        request = points.dev;
    }
    E1Options options{};
    e1_default_options(&options);
    Part part(3, 1./64, stream);
    Outputs<Compact> outputs(request.count, Memory::device), result(request.count, Memory::pinned);
    std::array<Event, 4> events;
    for (int i = 0; i < 4; ++i) {
        auto t = time_gpu(part, options, request, points, outputs, result, stream, events, solver, block);
        std::cout << "profile repetition " << i << " kernel_ms=" << t.kernel << " wall_ms=" << t.wall << '\n';
    }
}

void dump_grid(const Stream& stream, unsigned cells, double radius, const char* filename) {
    auto request = plane_grid(cells);
    E1Options options{};
    e1_default_options(&options);
    Part part(3, radius, stream);
    require(deform::valid_request(part.host, options, request), "invalid grid export request");
    Outputs<E1Output> device(request.count, Memory::device), host(request.count, Memory::pinned);
    check(deform::launch(part.dev, options, request, device.view(), stream.id));
    host.download(device, stream.id);
    stream.sync();
    std::ofstream file(filename, std::ios::binary);
    require(bool(file), "cannot open grid export");
    const auto out = host.view();
    for (const auto* lane : {out.value, out.source_x, out.source_y, out.source_z, out.residual_inf}) {
        file.write(reinterpret_cast<const char*>(lane), request.count * sizeof(double));
    }
    file.write(reinterpret_cast<const char*>(out.numeric_status), request.count);
    file.write(reinterpret_cast<const char*>(out.guarded_sign), request.count);
    require(bool(file), "grid export failed");
}

void test_pipeline(const Stream& control, const char* path) {
    const auto grid = plane_grid(2048);
    Part part(3, 1./64, control);
    E1Options options{};
    e1_default_options(&options);
    Outputs<E1Output> cpu(grid.count, Memory::host);
    require(e1_baseline(part, options, grid, cpu.view()) == 0, "E1 pipeline reference failed");
    std::ofstream csv(path);
    require(bool(csv), "cannot open pipeline CSV");
    csv << std::setprecision(10) << "queries,streams,rep,wall_ms\n";

    struct Slice {
        Slice(const Queries& grid, Count begin, Count end)
            : q(grid), device(end-begin, Memory::device), host(end-begin, Memory::pinned) {
            q.first = begin;
            q.count = end-begin;
        }
        Queries q;
        Stream stream;
        Outputs<E1Output> device, host;
    };
    for (unsigned streams : {1, 2, 4, 8}) {
        std::vector<std::unique_ptr<Slice>> slices;
        for (unsigned i = 0; i < streams; ++i) {
            slices.emplace_back(std::make_unique<Slice>(grid, grid.count*i/streams, grid.count*(i+1)/streams));
        }
        for (int rep = -3; rep < 9; ++rep) {
            const auto start = Clock::now();
            for (const auto& slice : slices) {
                check(deform::launch(part.dev, options, slice->q, slice->device.view(), slice->stream.id));
                slice->host.download(slice->device, slice->stream.id);
            }
            for (const auto& slice : slices) slice->stream.sync();
            if (rep >= 0) csv << grid.count << ',' << streams << ',' << rep << ',' << milliseconds(start) << '\n';
        }
        const auto expected = cpu.view();
        for (const auto& slice : slices) {
            const auto actual = slice->host.view();
            for (Count i = 0; i < slice->q.count; ++i) {
                const auto original = slice->q.first + i;
                require(actual.value[i] == expected.value[original] &&
                            actual.numeric_status[i] == expected.numeric_status[original] &&
                            actual.guarded_sign[i] == expected.guarded_sign[original],
                        "pipeline slice differs from native E1");
            }
        }
        csv.flush();
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        cudaDeviceProp props{};
        int runtime{}, driver{};
        check(cudaGetDeviceProperties(&props, 0));
        check(cudaRuntimeGetVersion(&runtime));
        check(cudaDriverGetVersion(&driver));
        Stream stream;
        std::cout << std::setprecision(17) << props.name << " sm=" << props.major << props.minor
                  << " sms=" << props.multiProcessorCount << " runtime=" << runtime << " driver=" << driver
                  << " memory_bytes=" << props.totalGlobalMem << " copy_engines=" << props.asyncEngineCount << '\n';
        const std::string action = argc > 1 ? argv[1] : "";
        if (argc == 2 && (action == "--test" || action == "--validate")) parity(stream, action == "--validate");
        else if (argc == 3 && action == "--tune") tune(stream, argv[2]);
        else if (argc == 3 && action == "--pipeline") test_pipeline(stream, argv[2]);
        else if (argc == 4 && action == "--bench") benchmark(stream, argv[2], std::stoul(argv[3]));
        else if (argc == 5 && action == "--profile") {
            const std::string mode(argv[2]);
            const auto solver = mode == "indexed" ? Solver::indexed
                : mode == "scalar" ? Solver::scalar_pivot : Solver::strong_specialized;
            profile(stream, solver,
                    std::string(argv[3]) == "xyz", std::stoi(argv[4]));
        } else if (argc == 5 && action == "--dump-grid") {
            dump_grid(stream, std::stoul(argv[2]), std::stod(argv[3]), argv[4]);
        } else {
            std::cerr << "Use --test, --validate, --tune CSV, --bench CSV THREADS, --pipeline CSV, "
                         "--profile SOLVER dense|xyz BLOCK, or --dump-grid CELLS RADIUS FILE\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
