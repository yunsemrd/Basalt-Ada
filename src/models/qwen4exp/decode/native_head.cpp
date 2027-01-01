#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <unordered_map>
#include "basalt/log.hpp"

namespace basalt::core {

NativeHead::~NativeHead() {
    if (i8p_) cudaFree(i8p_);
    if (vproxy_) cudaFree(vproxy_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
}

bool NativeHead::plan_form(const std::vector<std::string>& shards, const ModelFile& mf, Form& out, std::string& err) {
    out = Form{};
    if (const Json* rec = mf.meta().get("head_i8")) {   // the int8 rows, the head's only form
        const Json *in = rec->get("in"), *n = rec->get("out");
        if (in == nullptr || n == nullptr) {
            err = "native head: meta.head_i8 has no shape";
            return false;
        }
        out.weight_bytes = basalt::kernels::w8a8_plane_bytes((long long) n->u64(), (int) in->u64());
        out.n_out = (int64_t) n->u64();
        out.i8 = true;
        return true;
    }
    try {
        const basalt::GgufModel model(shards);
        const basalt::TensorInfo* tensor = model.find("output.weight");
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2) {
            err = "native head: expected a natively supported output.weight";
            return false;
        }
        const int n_in = (int) tensor->shape[0], n_out = (int) tensor->shape[1];
        out.weight_bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, n_in, n_out);
        out.n_out = n_out;
        out.type = (int) tensor->type;
        if (out.type == 14 && basalt::kernels::q6k_vhead_supported(n_in, n_out, 1))
            out.vproxy_bytes = basalt::kernels::q6k_vproxy_bytes(n_in, (int64_t) n_out);
        out.planes = out.type == 8 && basalt::kernels::q80p_supported(n_in, 1);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load(const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out,
                      LoadPlan& reads, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    if (mf.meta().get("head_i8") != nullptr) return load_i8(mf, n_in, n_out, reads, err);
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const basalt::TensorInfo* tensor = model.find("output.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, basalt::kernels::native_q8_1_bytes((int) n_in, 1));
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        LoadItem it;   // read in the caller's pass; finish() rewrites the rows once they have landed
        it.file = reads.file(gguf.path(), gguf.file());
        it.off = gguf.data_start() + tensor->offset;
        it.bytes = bytes;
        it.dev = weights;
        it.device = dev;
        reads.add(it);
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // the verify head's 2-bit copy (packed by finish(); without it the exact head runs), held now with the rows
        if (type_ == 14 && basalt::kernels::q6k_vhead_supported((int) n_in, (int) n_out, 1)) {
            if (cudaMalloc(&vproxy_, basalt::kernels::q6k_vproxy_bytes((int) n_in, n_out)) != cudaSuccess) vproxy_ = nullptr;
            cudaGetLastError();
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

NativeHead::Form NativeHead::form() const {
    Form f;
    f.weight_bytes = bytes_;
    f.vproxy_bytes = vproxy_ != nullptr ? basalt::kernels::q6k_vproxy_bytes(n_in_, (int64_t) n_out_) : 0;
    f.n_out = n_out_;
    f.type = type_;
    f.i8 = i8p_ != nullptr;
    f.planes = planes_planned();
    return f;
}

bool NativeHead::planes_planned() const { return loaded() && type_ == 8 && basalt::kernels::q80p_supported(n_in_, 1); }

bool NativeHead::load_i8(const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err) {
    const Json* rec = mf.meta().get("head_i8");
    const Json *in = rec->get("in"), *out = rec->get("out"), *so = rec->get("scales_offset");
    const FileRange r = mf.range("head_i8");
    if (in == nullptr || out == nullptr || so == nullptr || r.empty() || (int64_t) in->u64() != n_in ||
        (int64_t) out->u64() != n_out || !basalt::kernels::i8p_supported((int) n_in) || n_out % 128 != 0) {
        err = "native head: meta.head_i8 does not describe an int8 head of the canonical dimensions";
        return false;
    }
    n_in_ = (int) n_in;
    n_out_ = (int) n_out;
    bytes_ = basalt::kernels::w8a8_plane_bytes(n_out_, n_in_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes_) != cudaSuccess ||
        cudaMalloc(&scratch_, basalt::kernels::native_q8_1_bytes((int) n_in, 1)) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        cudaGetLastError();
        err = "native head: no room for the int8 head";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int file = reads.file(r);
    const uint64_t codes = (uint64_t) n_in_ * (uint64_t) n_out_;
    LoadItem c;
    c.file = file;
    c.off = r.offset;
    c.bytes = codes;
    c.dev = p;
    c.device = dev;
    reads.add(c);
    LoadItem sc = c;
    sc.off = r.offset + so->u64();
    sc.bytes = (uint64_t) n_out_ * 4;
    sc.dev = static_cast<uint8_t*>(p) + ((codes + 15) & ~15ull);
    reads.add(sc);
    i8p_ = p;
    return true;
}

bool NativeHead::finish(std::string& err) {
    if (!loaded()) return true;
    if (i8p_ != nullptr) {   // the int8 rows as bit planes, in place: every kernel of this head reads them
        basalt::kernels::i8p_pack(i8p_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the int8 head's bit planes failed";
            return false;
        }
    }
    // a Q8_0 head in bit planes, rewritten in place: the same bytes per row, read by every kernel of this head
    if (planes_planned()) {
        basalt::kernels::q80p_pack(weights_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the bit planes failed";
            return false;
        }
        planes_ = true;
    }
    if (vproxy_ != nullptr) {   // packed once from the landed rows
        basalt::kernels::q6k_vproxy_pack(weights_, n_in_, n_out_, vproxy_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(vproxy_);
            vproxy_ = nullptr;
        }
        cudaGetLastError();
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (i8p_ != nullptr) {   // W8A8 on the int8 head's planes (the activations rounded once, from the floats)
            basalt::kernels::w8a8_quantize(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::i8p_head(i8p_, n_in_, n_out_, scratch_, 1, logits, stream);
        } else if (type_ == 13) {
            basalt::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (planes_) {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::q80p_mmvq(weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;

struct EmbedGatherCall {
    const NativeEmbed* self = nullptr;
    int32_t count = 0;
    bool use_hot = false;
};
}

struct NativeEmbed::DiskState {
    static constexpr size_t kAlign = 4096;
    static constexpr int64_t kMaxStaged = 256;
    static constexpr size_t kCacheBudgetBytes = 4ull << 20;

    std::string path;
    int unbuf_fd = -1;
    int buf_fd = -1;
    uint64_t base_off = 0;
    uint64_t file_size = 0;
    size_t row_bytes = 0;
    int64_t n_vocab = 0;

    uint8_t* io_buf = nullptr;
    size_t io_buf_bytes = 0;

    int32_t* h_tok = nullptr;
    uint8_t* h_rows = nullptr;
    void* d_rows_mapped = nullptr;
    uint8_t* d_rows_dev = nullptr;
    uint8_t* h_one = nullptr;
    void* d_one_mapped = nullptr;

    struct LruEntry {
        int32_t tok = -1;
        int32_t prev = -1;
        int32_t next = -1;
    };
    std::vector<LruEntry> entries;
    std::vector<uint8_t> cache_data;
    std::unordered_map<int32_t, int32_t> index;
    int32_t head = -1;
    int32_t tail = -1;
    size_t used = 0;

    EmbedGatherCall calls_hot[kMaxStaged + 1];
    EmbedGatherCall calls_all[kMaxStaged + 1];
    std::mutex mu;

    ~DiskState() {
        if (d_rows_dev) cudaFree(d_rows_dev);
        if (h_one) cudaFreeHost(h_one);
        if (h_rows) cudaFreeHost(h_rows);
        if (h_tok) cudaFreeHost(h_tok);
        if (io_buf) basalt::platform::free_aligned(io_buf);
        if (unbuf_fd >= 0) basalt::platform::close_fd(unbuf_fd);
        if (buf_fd >= 0) basalt::platform::close_fd(buf_fd);
    }

    void detach(int32_t s) {
        LruEntry& e = entries[(size_t) s];
        if (e.prev >= 0) entries[(size_t) e.prev].next = e.next;
        else head = e.next;
        if (e.next >= 0) entries[(size_t) e.next].prev = e.prev;
        else tail = e.prev;
        e.prev = e.next = -1;
    }

    void push_head(int32_t s) {
        LruEntry& e = entries[(size_t) s];
        e.prev = -1;
        e.next = head;
        if (head >= 0) entries[(size_t) head].prev = s;
        else tail = s;
        head = s;
    }

    void read_row_locked(int32_t tok, uint8_t* dst) {
        if (tok < 0 || tok >= n_vocab) {
            std::memset(dst, 0, row_bytes);
            return;
        }
        const auto it = index.find(tok);
        if (it != index.end()) {
            const int32_t slot = it->second;
            if (slot != head) {
                detach(slot);
                push_head(slot);
            }
            std::memcpy(dst, cache_data.data() + (size_t) slot * row_bytes, row_bytes);
            return;
        }
        const uint64_t abs_off = base_off + (uint64_t) tok * (uint64_t) row_bytes;
        bool ok = false;
        if (unbuf_fd >= 0 && io_buf != nullptr) {
            const uint64_t aligned_off = abs_off & ~(uint64_t) (kAlign - 1);
            const size_t lead = (size_t) (abs_off - aligned_off);
            const size_t need = lead + row_bytes;
            const size_t req = ((need + kAlign - 1) / kAlign) * kAlign;
            if (req <= io_buf_bytes) {
                size_t got = 0;
                while (got < need) {
                    const int64_t r = basalt::platform::pread(unbuf_fd, io_buf + got, req - got, aligned_off + got);
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    got += (size_t) r;
                }
                if (got >= need) {
                    std::memcpy(dst, io_buf + lead, row_bytes);
                    ok = true;
                }
            }
        }
        if (!ok) {
            if (buf_fd < 0) buf_fd = basalt::platform::open_fd_utf8(path);
            if (buf_fd >= 0) ok = basalt::platform::pread_all(buf_fd, dst, row_bytes, abs_off);
        }
        if (!ok) {
            std::memset(dst, 0, row_bytes);
            return;
        }
        if (!entries.empty()) {
            int32_t slot = -1;
            if (used < entries.size()) {
                slot = (int32_t) used++;
                push_head(slot);
            } else {
                slot = tail;
                index.erase(entries[(size_t) slot].tok);
                if (slot != head) {
                    detach(slot);
                    push_head(slot);
                }
            }
            entries[(size_t) slot].tok = tok;
            index[tok] = slot;
            std::memcpy(cache_data.data() + (size_t) slot * row_bytes, dst, row_bytes);
        }
    }
    static void CUDART_CB gather_host_fn(void* user) {
        NativeEmbed::disk_gather_cb(user);
    }
};

void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::NativeEmbed() = default;

NativeEmbed::~NativeEmbed() {
    disk_.reset();
    if (hot_) cudaFree(hot_);
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

uint64_t NativeEmbed::cache_bytes() const {
    return disk_ ? (uint64_t) disk_->cache_data.size() : 0;
}

void NativeEmbed::disk_gather_cb(void* user) {
    const auto* call = static_cast<const EmbedGatherCall*>(user);
    const NativeEmbed* self = call->self;
    DiskState& ds = *self->disk_;
    std::lock_guard<std::mutex> lk(ds.mu);
    const int32_t n = call->count;
    const bool use_hot = call->use_hot && self->n_hot_ > 0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t tok = ds.h_tok[i];
        if (use_hot && tok >= 0 && tok < self->n_hot_) continue;
        ds.read_row_locked(tok, ds.h_rows + (size_t) i * ds.row_bytes);
    }
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads,
                       std::string& err, bool low_ram) {
    try {
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const basalt::TensorInfo* t = model.find("token_embd.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !basalt::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = basalt::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || basalt::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        if (low_ram) {
            auto ds = std::make_unique<DiskState>();
            ds->path = gguf.path();
            ds->base_off = gguf.data_start() + t->offset;
            ds->file_size = gguf.file_size();
            ds->row_bytes = row_;
            ds->n_vocab = n_vocab;
            ds->unbuf_fd = basalt::platform::open_unbuffered(ds->path);
            if (ds->unbuf_fd < 0) {
                ds->buf_fd = basalt::platform::open_fd_utf8(ds->path);
                if (ds->buf_fd < 0) {
                    err = "native embedding (--low-ram): cannot open " + ds->path;
                    return false;
                }
            }
            ds->io_buf_bytes = ((row_ + 2 * DiskState::kAlign - 1) / DiskState::kAlign) * DiskState::kAlign;
            ds->io_buf = static_cast<uint8_t*>(basalt::platform::alloc_aligned(ds->io_buf_bytes, DiskState::kAlign));
            if (ds->io_buf == nullptr) {
                err = "native embedding (--low-ram): aligned I/O buffer allocation failed";
                return false;
            }
            const unsigned pin_flags = cudaHostAllocMapped | cudaHostAllocPortable;
            if (cudaHostAlloc((void**) &ds->h_tok, (size_t) DiskState::kMaxStaged * sizeof(int32_t), pin_flags) != cudaSuccess ||
                cudaHostAlloc((void**) &ds->h_rows, (size_t) DiskState::kMaxStaged * row_, pin_flags) != cudaSuccess ||
                cudaHostGetDevicePointer(&ds->d_rows_mapped, ds->h_rows, 0) != cudaSuccess ||
                cudaHostAlloc((void**) &ds->h_one, row_, pin_flags) != cudaSuccess ||
                cudaHostGetDevicePointer(&ds->d_one_mapped, ds->h_one, 0) != cudaSuccess) {
                cudaGetLastError();
                err = "native embedding (--low-ram): cannot allocate small pinned staging buffers";
                return false;
            }
            const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
            if (cudaMalloc(&hot_, (size_t) n_hot * row_) == cudaSuccess) {
                n_hot_ = n_hot;
                cudaGetDevice(&hot_device_);
                LoadItem hot;
                hot.file = reads.file(gguf.path(), gguf.file());
                hot.off = ds->base_off;
                hot.bytes = (uint64_t) n_hot * row_;
                hot.dev = hot_;
                hot.device = hot_device_;
                reads.add(hot);
                if (cudaMalloc((void**) &ds->d_rows_dev, (size_t) DiskState::kMaxStaged * row_) != cudaSuccess) {
                    ds->d_rows_dev = nullptr;
                    cudaGetLastError();
                }
            } else {
                if (hot_) cudaFree(hot_);
                hot_ = nullptr;
                cudaGetLastError();
            }
            const size_t slots = std::clamp<size_t>(DiskState::kCacheBudgetBytes / std::max<size_t>(row_, 1), 256, 2048);
            ds->entries.resize(slots);
            ds->cache_data.resize(slots * row_);
            ds->index.reserve(slots * 2);
            for (int32_t k = 0; k <= DiskState::kMaxStaged; ++k) {
                ds->calls_hot[k] = EmbedGatherCall{this, k, true};
                ds->calls_all[k] = EmbedGatherCall{this, k, false};
            }
            low_ram_ = true;
            disk_ = std::move(ds);
            type_ = (int) t->type;
            n_embd_ = n_embd;
            n_vocab_ = n_vocab;
            return true;
        }
        LoadItem it;   // the table, read in the caller's pass
        it.file = reads.file(gguf.path(), gguf.file());
        it.off = gguf.data_start() + t->offset;
        it.bytes = bytes_;
        if (cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess) {
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB, nor place it in VRAM";
                return false;
            }
            it.dev = d;
            cudaGetDevice(&it.device);
            reads.add(it);
            basalt::log::warn("basalt", "native embedding: cannot pin %llu MiB, kept in VRAM instead",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            it.host = (uint8_t*) host_;
            reads.add(it);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
            // the hot rows: without the VRAM for them every row stays on the mapped path
            const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
            if (cudaMalloc(&hot_, (size_t) n_hot * row_) == cudaSuccess) {
                n_hot_ = n_hot;
                cudaGetDevice(&hot_device_);
                LoadItem hot;   // copied from the table once it has landed
                hot.from = (const uint8_t*) host_;
                hot.bytes = (uint64_t) n_hot * row_;
                hot.dev = hot_;
                hot.device = hot_device_;
                hot.count = 0;
                reads.add(hot);
            } else {
                if (hot_) cudaFree(hot_);
                hot_ = nullptr;
                cudaGetLastError();
            }
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    if (n_tok <= 0) return;
    int dev = 0;
    cudaGetDevice(&dev);
    const bool hot = dev == hot_device_;
    if (low_ram_) {
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        DiskState& ds = *disk_;
        for (int64_t off = 0; off < n_tok; off += DiskState::kMaxStaged) {
            const int64_t k = std::min<int64_t>(DiskState::kMaxStaged, n_tok - off);
            cudaMemcpyAsync(ds.h_tok, tokens + off, (size_t) k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            const EmbedGatherCall& call = hot ? ds.calls_hot[k] : ds.calls_all[k];
            cudaLaunchHostFunc(s, DiskState::gather_host_fn, const_cast<EmbedGatherCall*>(&call));
            if (hot && ds.d_rows_dev != nullptr) {
                cudaMemcpyAsync(ds.d_rows_dev, ds.h_rows, (size_t) k * row_, cudaMemcpyHostToDevice, s);
                basalt::kernels::iq_embed_rows_staged(type_, ds.d_rows_dev, row_, tokens + off, k, n_embd_,
                                                      out + off * n_embd_, stream, hot_, n_hot_);
            } else {
                basalt::kernels::iq_embed_rows_staged(type_, ds.d_rows_mapped, row_, tokens + off, k, n_embd_,
                                                      out + off * n_embd_, stream, hot ? hot_ : nullptr,
                                                      hot ? n_hot_ : 0);
            }
        }
        return;
    }
    basalt::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream, hot ? hot_ : nullptr,
                                   hot ? n_hot_ : 0);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    if (low_ram_) {
        if (token >= 0 && token < n_hot_ && dev == hot_device_ && hot_ != nullptr) {
            basalt::kernels::iq_dequant_f32(type_, (const uint8_t*) hot_ + (size_t) token * row_, n_embd_, out, stream);
            return;
        }
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        cudaStreamSynchronize(s);
        DiskState& ds = *disk_;
        {
            std::lock_guard<std::mutex> lk(ds.mu);
            ds.read_row_locked((int32_t) token, ds.h_one);
        }
        basalt::kernels::iq_dequant_f32(type_, ds.d_one_mapped, n_embd_, out, stream);
        return;
    }
    const uint8_t* table = (const uint8_t*) (token < n_hot_ && dev == hot_device_ ? hot_ : dev_);
    basalt::kernels::iq_dequant_f32(type_, table + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace basalt::core
