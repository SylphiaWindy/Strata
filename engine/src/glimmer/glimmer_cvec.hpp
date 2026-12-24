#pragma once
// engine/src/glimmer/glimmer_cvec.hpp - control vector (cvec) for the Glimmer
// target, ported from the muse-glimmer15-sm86 fork's glimmer15 runner.
//
// Host-only: parses a GGUF "controlvector" file holding one F32 direction per
// layer (direction.<layer>, 6656-wide), normalizes each direction, and keeps
// the layer range / scale the CLI asked for. The CUDA side applies it in
// glimmer_kernels.cuh (launch_cvec_project) after a layer's FFN residual
// write, projecting the direction out of the residual (project mode only,
// matching the fork: res -= scale * (res . v) * v, v unit).
//
// Ported from fork-port/engine/src/glimmer15/runner/control.{hpp,cpp}
// (Control::load). Differences, on purpose:
//  * controlvector.model_hint / layer_count are no longer rejected when they
//    differ from "muse-glimmer" / 51: the file is accepted if the tensors
//    themselves are valid, so a vector made for another Glimmer build still
//    loads (a warning is printed instead).
//  * tensor count is not required to be exactly 51: any subset of
//    direction.1..direction.51 is accepted; layers without a direction are
//    skipped. The file length is checked against the declared tensors.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace strata::glimmer {

struct GlimmerCvec {
    static constexpr int kWidth = 6656;   // muse-glimmer n_embd
    static constexpr int kMaxLayer = 51;  // direction layers are 1..51
    std::vector<float> directions;       // [kMaxLayer][kWidth], layer l at (l-1)*kWidth
    int first = 1;
    int last = 51;
    float scale = 1.0f;
    bool active() const { return !directions.empty() && scale != 0.0f; }
    bool covers(int layer) const { return active() && layer >= first && layer <= last; }
};

// Parse `path` into `out`. Returns false and sets `err` on any problem.
inline bool load_glimmer_cvec(const std::string& path, int first, int last, float scale,
                              GlimmerCvec& out, std::string& err) {
    out = GlimmerCvec{};
    out.first = first;
    out.last = last;
    out.scale = scale;
    if (path.empty()) return true;
    if (!(first >= 1 && first <= last && last <= GlimmerCvec::kMaxLayer && std::isfinite(scale))) {
        err = "cvec: invalid layer range or scale";
        return false;
    }
    struct Reader {
        std::ifstream f;
        bool read_bytes(void* dst, std::size_t n) { return bool(f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n))); }
        // Local classes cannot have template members, so concrete overloads.
        std::uint32_t get_u32() { std::uint32_t x = 0; (void)read_bytes(&x, sizeof x); return x; }
        std::uint64_t get_u64() { std::uint64_t x = 0; (void)read_bytes(&x, sizeof x); return x; }
        std::string str() {
            const auto size = get_u64();
            if (size > 4096) return {};
            std::string s(static_cast<std::size_t>(size), ' ');
            (void)read_bytes(s.data(), s.size());
            return s;
        }
    };
    Reader r{std::ifstream(path, std::ios::binary)};
    if (!r.f.is_open()) { err = "cvec: cannot open GGUF: " + path; return false; }
    if (r.get_u32() != 0x46554747u || r.get_u32() != 3u) {
        err = "cvec: expected GGUF v3"; return false;
    }
    const std::uint64_t ntensors = r.get_u64();
    if (ntensors == 0 || ntensors > 256) { err = "cvec: implausible tensor count"; return false; }
    const std::uint64_t nmeta = r.get_u64();
    if (nmeta > 128) { err = "cvec: too many metadata fields"; return false; }
    bool have_arch = false;
    std::set<std::string> keys;
    for (std::uint64_t i = 0; i < nmeta; ++i) {
        const std::string key = r.str();
        if (!keys.insert(key).second) { err = "cvec: duplicate metadata field " + key; return false; }
        const std::uint32_t type = r.get_u32();
        if (key == "general.architecture") {
            if (type != 8 || r.str() != "controlvector") { err = "cvec: general.architecture is not 'controlvector'"; return false; }
            have_arch = true;
        } else if (key == "controlvector.model_hint") {
            if (type != 8) { err = "cvec: bad model_hint type"; return false; }
            const std::string hint = r.str();
            if (hint != "muse-glimmer")
                std::fprintf(stderr, "strata-glimmer: cvec %s was made for '%s'\n", path.c_str(), hint.c_str());
        } else if (key == "controlvector.layer_count") {
            if (type != 4) { err = "cvec: bad layer_count type"; return false; }
            (void)r.get_u32(); // informational only
        } else if (key == "general.alignment") {
            if (type != 4 || r.get_u32() != 32) { err = "cvec: unsupported general.alignment"; return false; }
        } else if (type == 8) {
            (void)r.str();
        } else if (type == 4) {
            (void)r.get_u32();
        } else {
            err = "cvec: unsupported metadata type for " + key; return false;
        }
    }
    if (!have_arch) { err = "cvec: missing general.architecture"; return false; }

    struct Slot { std::uint64_t offset; int layer; };
    std::vector<Slot> slots;
    std::set<std::uint64_t> offsets;
    constexpr std::size_t kBytes = static_cast<std::size_t>(GlimmerCvec::kWidth) * sizeof(float);
    for (std::uint64_t i = 0; i < ntensors; ++i) {
        const std::string name = r.str();
        if (name.rfind("direction.", 0) != 0) { err = "cvec: unexpected tensor " + name; return false; }
        int layer = 0;
        try { layer = std::stoi(name.substr(10)); } catch (...) { err = "cvec: bad tensor name " + name; return false; }
        if (layer < 1 || layer > GlimmerCvec::kMaxLayer || name != "direction." + std::to_string(layer)) {
            err = "cvec: invalid layer in tensor " + name; return false;
        }
        if (r.get_u32() != 1 || r.get_u64() != static_cast<std::uint64_t>(GlimmerCvec::kWidth) ||
            r.get_u32() != 0) {
            err = "cvec: tensor " + name + " must be F32[" + std::to_string(GlimmerCvec::kWidth) + "]"; return false;
        }
        const std::uint64_t offset = r.get_u64();
        if (offset % kBytes != 0 || !offsets.insert(offset).second) {
            err = "cvec: bad tensor offset for " + name; return false;
        }
        slots.push_back({offset, layer});
    }
    if (slots.empty()) { err = "cvec: no direction.* tensors"; return false; }
    const std::uint64_t header_end = static_cast<std::uint64_t>(r.f.tellg());
    const std::uint64_t data_start = (header_end + 31) & ~std::uint64_t(31);
    r.f.seekg(0, std::ios::end);
    const std::uint64_t file_size = static_cast<std::uint64_t>(r.f.tellg());
    std::uint64_t max_end = 0;
    for (const Slot& s : slots) max_end = std::max(max_end, s.offset + kBytes);
    if (file_size != data_start + max_end) {
        err = "cvec: file length does not match tensor data"; return false;
    }
    std::vector<float> all(static_cast<std::size_t>(GlimmerCvec::kMaxLayer) * GlimmerCvec::kWidth, 0.0f);
    std::vector<char> have(GlimmerCvec::kMaxLayer + 1, 0);
    r.f.seekg(static_cast<std::streamoff>(data_start));
    for (const Slot& s : slots) {
        if (have[s.layer]) { err = "cvec: duplicate direction for layer " + std::to_string(s.layer); return false; }
        have[s.layer] = 1;
        float* v = all.data() + static_cast<std::size_t>(s.layer - 1) * GlimmerCvec::kWidth;
        r.f.seekg(static_cast<std::streamoff>(data_start + s.offset));
        if (!r.read_bytes(v, kBytes)) { err = "cvec: truncated tensor"; return false; }
        double sum = 0.0;
        for (int j = 0; j < GlimmerCvec::kWidth; ++j) sum += static_cast<double>(v[j]) * v[j];
        if (!(sum > 0.0) || !std::isfinite(sum)) { err = "cvec: invalid norm for layer " + std::to_string(s.layer); return false; }
        const double inv = 1.0 / std::sqrt(sum);
        for (int j = 0; j < GlimmerCvec::kWidth; ++j) v[j] = static_cast<float>(v[j] * inv);
    }
    out.directions.swap(all);
    if (scale == 0.0f) out.directions.clear();
    return true;
}

} // namespace strata::glimmer
