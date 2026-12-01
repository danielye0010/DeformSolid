#include "interval.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace e4 {
namespace {
constexpr unsigned block = 128;
constexpr e1_u64 max_batch = 1 << 20;
constexpr auto disabled_failure = ~e1_u64(0);
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T, bool Device>
class Buffer {
public:
    explicit Buffer(e1_u64 count) {
        if constexpr (Device) check(cudaMalloc(reinterpret_cast<void**>(&p), count*sizeof(T)));
        else check(cudaMallocHost(reinterpret_cast<void**>(&p), count*sizeof(T)));
    }
    ~Buffer() { if constexpr (Device) cudaFree(p); else cudaFreeHost(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* p{};
};

template<bool Device>
struct Full {
    explicit Full(e1_u64 n) : stride(n), values(13*n), bytes(4*n), counts(2*n) {}
    E1Output view() const {
        auto x = values.p; auto b = bytes.p; auto c = counts.p; auto n = stride;
        return {x,x+n,x+2*n,x+3*n,x+4*n,x+5*n,x+6*n,x+7*n,x+8*n,x+9*n,x+10*n,x+11*n,x+12*n,
                b,b+n,b+2*n,reinterpret_cast<e1_i8*>(b+3*n),c,c+n};
    }
    e1_u64 stride;
    Buffer<double,Device> values;
    Buffer<e1_u8,Device> bytes;
    Buffer<e1_u32,Device> counts;
};

template<bool Device>
struct Compact {
    explicit Compact(e1_u64 n) : stride(n), values(n), bytes(2*n) {}
    deform::Compact view() const { return {values.p,bytes.p,reinterpret_cast<e1_i8*>(bytes.p+stride)}; }
    e1_u64 stride;
    Buffer<double,Device> values;
    Buffer<e1_u8,Device> bytes;
};

template<bool Device>
struct Enclosures {
    explicit Enclosures(e1_u64 n) : stride(n), values(3*n), bytes(n) {}
    CertificateView view() const { return {values.p,values.p+stride,values.p+2*stride,bytes.p}; }
    e1_u64 stride;
    Buffer<double,Device> values;
    Buffer<e1_u8,Device> bytes;
};

struct Stream {
    Stream() { check(cudaStreamCreateWithFlags(&id,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(id); }
    void sync() const { check(cudaStreamSynchronize(id)); }
    cudaStream_t id{};
};
struct Event {
    Event() { check(cudaEventCreate(&id)); }
    ~Event() { cudaEventDestroy(id); }
    void record(Stream& s) { check(cudaEventRecord(id,s.id)); }
    double since(const Event& start) const {
        float ms{};
        check(cudaEventElapsedTime(&ms,start.id,id));
        return ms;
    }
    cudaEvent_t id{};
};

struct Context {
    explicit Context(int n) : cells(n), count(e1_u64(n+1)*(n+1)), batch(std::min(count,max_batch)),
        host_full(batch), device_full(batch), host_dense(count), device_dense(count),
        host_proof(batch), device_proof(batch), host_ids(batch), device_ids(batch),
        host_force(n <= 64 ? count : 1), device_force(n <= 64 ? count : 1), device_holes(12) {
        check(cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,0));
    }
    int cells, sm_count{};
    e1_u64 count, batch;
    Stream stream;
    std::array<Event,5> events;
    Full<false> host_full; Full<true> device_full;
    Compact<false> host_dense; Compact<true> device_dense;
    Enclosures<false> host_proof; Enclosures<true> device_proof;
    Buffer<e1_u64,false> host_ids; Buffer<e1_u64,true> device_ids;
    Buffer<e1_u8,false> host_force; Buffer<e1_u8,true> device_force;
    Buffer<double,true> device_holes;
};

struct Model {
    explicit Model(const Config& config, Context& context, bool gpu) :
        cert{config.z, {config.window[0],config.window[1],config.window[2],config.window[3]},
             1.-config.q, config.lipschitz, unsigned(config.cells), unsigned(config.model)} {
        e1_default_model(config.model,config.radius,&host,holes);
        e1_default_options(&options);
        request.n = config.cells;
        request.count = context.count;
        request.plane = {{0,0,config.z},{1,0,0},{0,1,0}};
        request.window = {{config.window[0],config.window[1]},{config.window[2],config.window[3]}};
        if (!deform::valid_request(host,options,request)) throw std::runtime_error("invalid E1 model");
        device = host;
        if (gpu) {
            device.holes = context.device_holes.p;
            check(cudaMemcpyAsync(context.device_holes.p,holes,12*sizeof(double),cudaMemcpyHostToDevice,context.stream.id));
            context.stream.sync();
        }
    }
    double holes[12]{};
    E1Model host{}, device{};
    E1Options options{};
    deform::Queries request{};
    CertInput cert;
};

template<class T>
void copy(T* output, const T* input, e1_u64 n, cudaMemcpyKind kind, Stream& stream) {
    check(cudaMemcpyAsync(output,input,n*sizeof(T),kind,stream.id));
}

template<class View>
void evaluate_cpu(const Model& model, const deform::Queries& q, View out, int threads) {
    #pragma omp parallel num_threads(threads) if(q.count >= 4096)
    {
        const int id = omp_get_thread_num(), workers = omp_get_num_threads();
        deform::cpu_range(model.host,model.options,q,out,q.count*id/workers,q.count*(id+1)/workers);
    }
}

void finish_request(Context& c, Level& level, e1_u64 n, Clock::time_point start, bool qualified) {
    c.events[4].record(c.stream);
    c.stream.sync();
    level.request_wall += elapsed(start);
    level.blocks += (n+block-1)/block;
    level.h2d += c.events[1].since(c.events[0]);
    level.kernel += c.events[2].since(c.events[1]);
    if (qualified) level.qualify_gpu += c.events[3].since(c.events[2]);
    level.d2h += c.events[4].since(c.events[3]);
}

void dense(Context& c, const Config& cfg, const Model& model, Mode mode, double* raster,
           Level& level, Result& result) {
    auto q = model.request;
    auto host = c.host_dense.view();
    const bool fail = cfg.failed_id != disabled_failure;
    if (fail) {
        std::fill_n(c.host_force.p,q.count,e1_u8(0));
        c.host_force.p[cfg.failed_id] = 1;
        q.force_failure = c.host_force.p;
    }
    auto start = Clock::now();
    if (mode == dense_cpu) {
        evaluate_cpu(model,q,deform::Compact{raster,host.status,host.guarded_sign},cfg.threads);
        level.solve_cpu = elapsed(start);
    } else {
        const auto d = c.device_dense.view();
        c.events[0].record(c.stream);
        if (fail) {
            q.force_failure = c.device_force.p;
            copy(c.device_force.p,c.host_force.p,q.count,cudaMemcpyHostToDevice,c.stream);
        }
        c.events[1].record(c.stream);
        check(deform::launch(model.device,model.options,q,d,c.stream.id,block));
        c.events[2].record(c.stream);
        c.events[3].record(c.stream);
        copy(host.value,d.value,q.count,cudaMemcpyDeviceToHost,c.stream);
        copy(c.host_dense.bytes.p,c.device_dense.bytes.p,2*q.count,cudaMemcpyDeviceToHost,c.stream);
        finish_request(c,level,q.count,start,false);
        level.h2d_bytes = fail ? q.count : 0;
        level.d2h_bytes = 10*q.count;
        const auto assemble = Clock::now();
        std::copy_n(host.value,q.count,raster);
        result.raster = elapsed(assemble);
    }
    result.queries = level.queries = q.count;
    result.levels = 1;
    result.failures = std::count_if(host.status,host.status+q.count,[](e1_u8 code) { return code != E1_OK; });
}

struct Tile { int x, y, span; };
struct Leaf { Tile tile; Status status; };
struct Sample { double value; Certificate cert; };

std::array<e1_u64,4> corners(Tile t, e1_u64 width) {
    const auto id = t.y*width+t.x;
    const auto down_id = id+t.span*width;
    return {id,id+t.span,down_id,down_id+t.span};
}

struct Thresholds {
    Thresholds(const Config& cfg, double radius)
        : local(cfg.local), reach_base((I(cfg.alpha)*I(radius)).hi) {
        const auto w = (I(radius)/2.).hi;
        global = (I(cfg.lipschitz)*I(cfg.alpha)*w).hi;
        if (local) {
            for (int i = 0; i < 64; ++i) {
                const I margin = I(1)-cfg.cell_q[i];
                const auto alpha = (I(1)*I(down(1/margin.hi),up(1/margin.lo))).hi;
                cells[i] = (I(cfg.lipschitz)*I(alpha)*w).hi;
            }
        }
    }
    bool local;
    double reach_base, global, cells[64]{};
};

double local_threshold(const Config& cfg, const Certificate& p, const Thresholds& level) {
    const double reach = up(p.error+level.reach_base);
    if (!finite(reach)) return level.global;
    const double x[] = {p.x,p.y,p.z};
    int first[3]{4,4,4}, last[3]{-1,-1,-1};
    for (int dim = 0; dim < 3; ++dim) {
        const auto lo = clip(down(x[dim]-reach)), hi = clip(up(x[dim]+reach));
        for (int k = 0; k < 4; ++k) {
            if (hi < k/4. || lo > (k+1)/4.) continue;
            first[dim] = std::min(first[dim],k);
            last[dim] = k;
        }
        if (last[dim] < 0) return level.global;
    }
    int best = 16*first[0]+4*first[1]+first[2];
    for (int a = first[0]; a <= last[0]; ++a)
        for (int b = first[1]; b <= last[1]; ++b)
            for (int c = first[2]; c <= last[2]; ++c) {
                const int index = 16*a+4*b+c;
                if (cfg.cell_q[index] > cfg.cell_q[best]) best = index;
            }
    return level.cells[best];
}

Status classify(const Config& cfg, const std::array<e1_u64,4>& ids,
                const std::vector<int>& lookup, const std::vector<Sample>& samples, const Thresholds& level) {
    double lower = INFINITY, upper = -INFINITY;
    for (auto id : ids) {
        const auto& p = samples[lookup[id]].cert;
        if (!p.ok) return unknown;
        lower = min(lower,p.lower);
        upper = max(upper,p.upper);
    }
    const auto threshold = level.local ? local_threshold(cfg,samples[lookup[ids[0]]].cert,level) : level.global;
    if (lower > threshold) return positive;
    if (upper < -threshold) return negative;
    return active;
}

void selected(Context& c, const Config& cfg, const Model& model, Mode mode,
              const e1_u64* ids, e1_u64 n, Sample* samples, Level& level, bool verify) {
    auto q = model.request;
    q.ids = ids; q.count = n;
    const auto host = c.host_full.view();
    const auto dev = c.device_full.view();
    const auto hproof = c.host_proof.view();
    const auto dproof = c.device_proof.view();
    const bool gpu = mode != adaptive_cpu;
    const bool gpu_proof = mode == adaptive_cuda_cert;
    const bool fail = cfg.failed_id != disabled_failure;
    const auto start = Clock::now();
    if (fail) {
        for (e1_u64 i = 0; i < n; ++i) c.host_force.p[i] = ids[i] == cfg.failed_id;
        q.force_failure = c.host_force.p;
    }
    if (!gpu) {
        evaluate_cpu(model,q,host,cfg.threads);
        level.solve_cpu += elapsed(start);
    } else {
        std::copy_n(ids,n,c.host_ids.p);
        c.events[0].record(c.stream);
        copy(c.device_ids.p,c.host_ids.p,n,cudaMemcpyHostToDevice,c.stream);
        q.ids = c.device_ids.p;
        if (fail) {
            copy(c.device_force.p,c.host_force.p,n,cudaMemcpyHostToDevice,c.stream);
            q.force_failure = c.device_force.p;
        }
        c.events[1].record(c.stream);
        check(deform::launch(model.device,model.options,q,dev,c.stream.id,block));
        c.events[2].record(c.stream);
        if (gpu_proof) check(qualify_on_device(model.cert,model.device.holes,dev,q.ids,n,dproof,cfg.local,c.stream.id));
        c.events[3].record(c.stream);
        copy(host.value,dev.value,n,cudaMemcpyDeviceToHost,c.stream);
        if (!gpu_proof || cfg.local || verify) {
            copy(host.source_x,dev.source_x,n,cudaMemcpyDeviceToHost,c.stream);
            copy(host.source_y,dev.source_y,n,cudaMemcpyDeviceToHost,c.stream);
            copy(host.source_z,dev.source_z,n,cudaMemcpyDeviceToHost,c.stream);
        }
        if (gpu_proof) {
            copy(hproof.lower,dproof.lower,n,cudaMemcpyDeviceToHost,c.stream);
            copy(hproof.upper,dproof.upper,n,cudaMemcpyDeviceToHost,c.stream);
            copy(hproof.ok,dproof.ok,n,cudaMemcpyDeviceToHost,c.stream);
            if (cfg.local) copy(hproof.error,dproof.error,n,cudaMemcpyDeviceToHost,c.stream);
        }
        if (!gpu_proof || verify) {
            copy(host.numeric_status,dev.numeric_status,n,cudaMemcpyDeviceToHost,c.stream);
        }
        finish_request(c,level,n,start,gpu_proof);
        level.h2d_bytes += n*(8+fail);
        level.d2h_bytes += n*(gpu_proof ? (cfg.local ? 57 : 25) : 33);
    }
    const auto qualification_start = Clock::now();
    e1_u64 mismatches = 0;
    #pragma omp parallel for num_threads(cfg.threads) schedule(static) if(n >= 4096) reduction(+:mismatches)
    for (e1_u64 i = 0; i < n; ++i) {
        Certificate cert;
        if (gpu_proof) {
            cert = {hproof.lower[i],hproof.upper[i],0.,0.,0.,0.,hproof.ok[i]};
            if (cfg.local) {
                cert.error = hproof.error[i]; cert.x = host.source_x[i]; cert.y = host.source_y[i]; cert.z = host.source_z[i];
            }
            if (verify) {
                const auto ref = certify(model.cert,model.holes,ids[i],host.source_x[i],host.source_y[i],
                                         host.source_z[i],host.numeric_status[i]);
                mismatches += cert.ok != ref.ok || cert.lower != ref.lower || cert.upper != ref.upper ||
                              (cfg.local && cert.error != ref.error);
            }
        } else {
            cert = certify(model.cert,model.holes,ids[i],host.source_x[i],host.source_y[i],
                           host.source_z[i],host.numeric_status[i]);
        }
        samples[i] = {cert.ok ? host.value[i] : double(NAN),cert};
    }
    if (mismatches) throw std::runtime_error("Device enclosure does not match host");
    level.qualify_cpu += elapsed(qualification_start);
}

void adaptive(Context& c, const Config& cfg, const Model& model, Mode mode, double* raster,
              signed char* masks, Level* levels, Result& result) {
    const auto init = Clock::now();
    std::vector<int> lookup(c.count,-1);
    std::vector<Tile> front{{0,0,c.cells}}, next;
    std::vector<Leaf> leaves;
    std::vector<e1_u64> ids, fresh;
    std::vector<Sample> samples;
    const auto width = e1_u64(c.cells+1);
    result.prepare += elapsed(init);
    for (unsigned depth = 0; !front.empty(); ++depth) {
        auto& level = levels[depth];
        auto tick = Clock::now();
        level = {};
        level.tiles = front.size();
        fresh.clear();
        for (auto tile : front) {
            for (auto id : corners(tile,width)) {
                if (lookup[id] == -1) {
                    lookup[id] = -2;
                    fresh.push_back(id);
                }
            }
        }
        // E0 sorts each level's unique corner IDs before dispatch.
        std::sort(fresh.begin(),fresh.end());
        const auto begin = ids.size();
        ids.insert(ids.end(),fresh.begin(),fresh.end());
        samples.resize(ids.size());
        level.queries = fresh.size();
        level.scheduling += elapsed(tick);
        for (e1_u64 k = 0; k < fresh.size(); k += c.batch) {
            selected(c,cfg,model,mode,fresh.data()+k,std::min<e1_u64>(c.batch,fresh.size()-k),
                     samples.data()+begin+k,level,masks != nullptr);
        }

        tick = Clock::now();
        for (std::size_t k = begin; k < ids.size(); ++k) {
            lookup[ids[k]] = static_cast<int>(k);
            result.failures += !samples[k].cert.ok;
        }
        const int span = front.front().span;
        const I hu = (I(cfg.window[2])-cfg.window[0])*I(double(span)/c.cells);
        const I hv = (I(cfg.window[3])-cfg.window[1])*I(double(span)/c.cells);
        const double radius = (I(max(hu.hi,hv.hi))*cfg.basis_norm).hi;
        const Thresholds thresholds(cfg,radius);
        next.clear();
        for (auto tile : front) {
            const auto status = classify(cfg,corners(tile,width),lookup,samples,thresholds);
            if (!depth) result.root_status = status;
            if (status == positive) ++level.positive;
            else if (status == negative) ++level.negative;
            else if (status == active) ++level.active;
            else ++level.unknown;
            if (status == positive || status == negative || span == 1) {
                leaves.push_back({tile,status});
                result.unknown_leaves += status == unknown;
            } else {
                const auto h = span/2;
                for (int y : {0,h}) for (int x : {0,h}) next.push_back({tile.x+x,tile.y+y,h});
            }
        }
        next.swap(front);
        level.scheduling += elapsed(tick);
        ++result.levels;
    }
    result.queries = ids.size();
    result.leaves = leaves.size();
    const auto tick = Clock::now();
    std::fill_n(raster,c.count,double(NAN));
    for (const auto& leaf : leaves) {
        const auto [x,y,span] = leaf.tile;
        if (leaf.status == positive || leaf.status == negative) {
            for (int j = y; j <= y+span; ++j) std::fill_n(raster+j*width+x,span+1,double(leaf.status));
        }
        if (masks) {
            for (int j = y; j < y+span; ++j) std::fill_n(masks+e1_u64(j)*c.cells+x,span,leaf.status);
        }
    }
    for (e1_u64 i = 0; i < ids.size(); ++i) raster[ids[i]] = samples[i].value;
    result.raster = elapsed(tick);
}

void save_error(char* message, int capacity, const std::exception& error) {
    if (message && capacity > 0) std::snprintf(message,capacity,"%s",error.what());
}
}  // namespace
}  // namespace e4

extern "C" void* e4_create(int cells, char* error, int capacity) {
    try {
        if (cells < 1 || cells > 4096 || (cells & (cells-1))) throw std::runtime_error("invalid E4 grid");
        return new e4::Context(cells);
    } catch (const std::exception& failure) { e4::save_error(error,capacity,failure); return nullptr; }
}
extern "C" void e4_destroy(void* c) { delete static_cast<e4::Context*>(c); }
extern "C" int e4_run(void* c, const e4::Config* cfg, int mode, double* raster, signed char* masks,
                      e4::Level* levels, e4::Result* result, char* error, int capacity) {
    using namespace e4;
    try {
        const auto start = Clock::now();
        auto& context = *static_cast<Context*>(c);
        static constexpr double expected_q[] = {0.,7./32,15./32,15./16};
        if (cfg->cells != context.cells || cfg->threads < 1 || cfg->model < 0 || cfg->model > 3 ||
            mode < dense_cpu || mode > adaptive_cuda_cert || cfg->q != expected_q[cfg->model] ||
            cfg->alpha < 1./(1.-cfg->q) || cfg->lipschitz < ::sqrt(2.) || cfg->basis_norm < 1. ||
            (cfg->failed_id != disabled_failure && (context.cells > 64 || cfg->failed_id >= context.count)))
            throw std::runtime_error("invalid E4 case");
        *result = {};
        const bool gpu = mode >= dense_cuda;
        const Model model(*cfg,context,gpu);
        result->sm_count = context.sm_count;
        result->prepare = elapsed(start);
        if (mode == dense_cpu || mode == dense_cuda) {
            levels[0] = {};
            dense(context,*cfg,model,static_cast<Mode>(mode),raster,levels[0],*result);
        } else {
            adaptive(context,*cfg,model,static_cast<Mode>(mode),raster,masks,levels,*result);
        }
        result->wall = elapsed(start);
        return 0;
    } catch (const std::exception& failure) { save_error(error,capacity,failure); return 1; }
}

extern "C" void e4_replay(const e4::Config* cfg, e1_u64 count, const e1_u64* ids,
                          const double* xyz, const e1_u8* ok, double* lower, double* upper, double* error) {
    using namespace e4;
    const CertInput input{cfg->z, {cfg->window[0],cfg->window[1],cfg->window[2],cfg->window[3]},
                          1.-cfg->q,cfg->lipschitz,unsigned(cfg->cells),unsigned(cfg->model)};
    E1Model part{};
    double holes[12];
    e1_default_model(cfg->model,cfg->radius,&part,holes);
    #pragma omp parallel for num_threads(cfg->threads) schedule(static)
    for (e1_u64 i = 0; i < count; ++i) {
        const auto row = certify(input,holes,ids[i],xyz[3*i],xyz[3*i+1],xyz[3*i+2],
                                 ok[i] ? E1_OK : E1_INVALID);
        lower[i] = row.lower;
        upper[i] = row.upper;
        error[i] = row.error;
    }
}
