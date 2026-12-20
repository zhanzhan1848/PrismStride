#include "PnnModel.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace prism::neural {
namespace {

static_assert(std::endian::native == std::endian::little);
constexpr u32 kMaxLayers = 16;
constexpr u32 kMaxWidth = 1024;
constexpr u32 kMaxTableFloats = 64u << 20;
constexpr std::size_t kMaxFileSize = kPnnHeaderSize + kMaxWidth * sizeof(u32) +
    kMaxLayers * 24 + sizeof(f32) *
    (kMaxTableFloats + kMaxLayers * (kMaxWidth * kMaxWidth * 9 + kMaxWidth));

struct Reader {
    const u8* data;
    size_t size;
    size_t pos = 0;
    bool fail = false;

    template <typename T>
    T Read() {
        if (fail || sizeof(T) > size - pos) { fail = true; return T{}; }
        T v;
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    void Skip(size_t bytes) {
        if (fail || bytes > size - pos) { fail = true; return; }
        pos += bytes;
    }
};

}  // namespace

bool ParsePnn(const u8* data, size_t size, NeuralNetwork& out, std::string* err) {
    auto set_err = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };
    if (!data || size < kPnnHeaderSize) return set_err("pnn: truncated header");

    Reader r{data, size};
    if (r.Read<u32>() != kPnnMagic) return set_err("pnn: bad magic");
    NeuralNetwork model;
    model.version = r.Read<u32>();
    if (model.version < kPnnVersion || model.version > kDensePnnVersion) {
        return set_err("pnn: unsupported version");
    }
    const u32 layer_count = r.Read<u32>();
    const u32 table_count = r.Read<u32>();
    model.input_dim = r.Read<u32>();
    model.output_dim = r.Read<u32>();
    const u32 param_count = r.Read<u32>();
    model.flags = r.Read<u32>();   // v1 reserved; v2 bit 0 is residual_rgb
    if (r.fail) return set_err("pnn: truncated header");
    const bool denseVersion = model.version == kDensePnnVersion;
    if (denseVersion && (param_count != 0 || table_count != 0 || model.flags != 0)) {
        return set_err("pnn: v3 requires identity feature encoding and no transforms");
    }

    if (layer_count == 0 || layer_count > kMaxLayers) return set_err("pnn: bad layer count");
    if (model.input_dim == 0 || model.input_dim > kMaxWidth ||
        model.output_dim == 0 || model.output_dim > kMaxWidth) {
        return set_err("pnn: implausible declared dims");
    }
    if (table_count > kMaxTableFloats) return set_err("pnn: table size implausible");
    if (param_count != 0 || table_count != 0) {
        if (param_count == 0 || param_count > (kMaxWidth - 2) / 2 ||
            model.input_dim != 2 * param_count + 2) {
            return set_err("pnn: invalid hash encoding dims");
        }
        const u32 features = 2 * param_count;
        if (table_count % features != 0 || !std::has_single_bit(table_count / features)) {
            return set_err("pnn: invalid hash table shape");
        }
    }

    model.level_res.resize(param_count);
    for (u32& resolution : model.level_res) resolution = r.Read<u32>();
    if (r.fail) return set_err("pnn: truncated encoding params");
    for (u32 resolution : model.level_res) {
        if (resolution == 0 || resolution > (1u << 24)) {
            return set_err("pnn: invalid hash resolution");
        }
    }

    // v1 层描述 12B（dense 隐式）；v2 层描述 24B：kind,in,out(u32×3) +
    // act,kernel,stride,pad(u8×4) + flags,reserved(u32×2)。与
    // train_denoiser.py export_pnn_v2 的 "<IIIBBBBII" 逐字节镜像。
    const bool v2 = model.version >= 2;
    model.layers.resize(layer_count);
    for (LayerDesc& d : model.layers) {
        if (v2) {
            u32 kind = r.Read<u32>();
            d.in_dim = r.Read<u32>();
            d.out_dim = r.Read<u32>();
            const u8 act = r.Read<u8>();
            d.kernel = r.Read<u8>();
            d.stride = r.Read<u8>();
            d.pad = r.Read<u8>();
            d.flags = r.Read<u32>();
            r.Skip(4);   // reserved
            if (r.fail) return set_err("pnn: truncated layer desc");
            if (kind > 1) return set_err("pnn: unknown layer kind");
            d.kind = static_cast<LayerKind>(kind);
            const auto lastActivation = denseVersion ? Activation::Tanh : Activation::Sigmoid;
            if (act > static_cast<u8>(lastActivation)) return set_err("pnn: unknown activation");
            if (denseVersion && (d.kind != LayerKind::Dense || d.flags || d.kernel || d.stride || d.pad)) {
                return set_err("pnn: v3 layer must be dense with no transforms");
            }
            d.activation = static_cast<Activation>(act);
        } else {
            d.in_dim = r.Read<u32>();
            d.out_dim = r.Read<u32>();
            const u8 act = r.Read<u8>();
            d.quant = r.Read<u8>();
            r.Skip(2);
            if (r.fail) return set_err("pnn: truncated layer desc");
            if (act > 2) return set_err("pnn: unknown activation");
            d.activation = static_cast<Activation>(act);
        }
        if (d.quant != 0) return set_err("pnn: only f32 quant supported");
        if (d.in_dim == 0 || d.in_dim > kMaxWidth ||
            d.out_dim == 0 || d.out_dim > kMaxWidth) {
            return set_err("pnn: implausible layer dims");
        }
        if (d.kind == LayerKind::Conv &&
            (d.kernel != 3 || d.stride != 1 || d.pad != 1)) {
            return set_err("pnn: only 3x3 s1 p1 conv supported");
        }
        if (d.kind == LayerKind::Conv && (d.flags & model.flags & 1u) &&
            model.input_dim < std::min(d.out_dim, 3u)) {
            return set_err("pnn: insufficient residual channels");
        }
    }
    // 层链闭合：首层吃 input_dim，末层吐 output_dim，逐层衔接。
    if (model.layers.front().in_dim != model.input_dim ||
        model.layers.back().out_dim != model.output_dim) {
        return set_err("pnn: layer chain does not match declared dims");
    }
    for (u32 l = 1; l < layer_count; ++l) {
        if (model.layers[l].in_dim != model.layers[l - 1].out_dim) {
            return set_err("pnn: layer chain broken");
        }
    }

    // 预算校验先于分配：table + 所有权重 f32 个数。
    size_t weight_floats = 0;
    // The layer, dimension and table caps above bound this sum below 1 GiB.
    for (LayerDesc& d : model.layers) {
        const size_t k = (d.kind == LayerKind::Conv) ? (size_t)d.kernel * d.kernel : 1;
        d.w_offset = static_cast<u32>(weight_floats);
        weight_floats += (size_t)d.in_dim * d.out_dim * k;
        d.b_offset = static_cast<u32>(weight_floats);
        weight_floats += d.out_dim;
    }
    const size_t need_bytes = r.pos + (table_count + weight_floats) * sizeof(f32);
    if (need_bytes > size) return set_err("pnn: truncated payload");
    if (need_bytes < size) return set_err("pnn: unexpected trailing payload");

    model.table.resize(table_count);
    model.weights.resize(weight_floats);
    if (table_count != 0) {
        std::memcpy(model.table.data(), data + r.pos, table_count * sizeof(f32));
    }
    std::memcpy(model.weights.data(), data + r.pos + table_count * sizeof(f32),
                weight_floats * sizeof(f32));
    const auto finite = [](f32 value) { return std::isfinite(value); };
    if (!std::all_of(model.table.begin(), model.table.end(), finite) ||
        !std::all_of(model.weights.begin(), model.weights.end(), finite)) {
        return set_err("pnn: non-finite coefficient");
    }
    out = std::move(model);
    if (err) err->clear();
    return true;
}

bool LoadPnnFile(const std::string& path, NeuralNetwork& out, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        if (err) *err = "pnn: cannot open " + path;
        return false;
    }
    const auto size = f.tellg();
    if (size < kPnnHeaderSize || size > static_cast<std::streamoff>(kMaxFileSize)) {
        if (err) *err = "pnn: file size outside supported range";
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<u8> bytes((size_t)size);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) {
        if (err) *err = "pnn: read failed " + path;
        return false;
    }
    return ParsePnn(bytes.data(), bytes.size(), out, err);
}

} // namespace prism::neural
