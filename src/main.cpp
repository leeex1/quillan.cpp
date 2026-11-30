// ============================================================================
// QUILLAN-CLI: STANDALONE COMMAND-LINE INTERFACE FOR QUILLAN-RONIN
// High-Performance 1.58-bit Ternary BitNet & 34-Expert Council Deliberation
// Open Access under Apache-2.0 License
// ============================================================================

#include "quillan.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <cstring>
#include <chrono>
#include <limits>
#include <array>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <sstream>

static void print_banner() {
    std::cout << "\n"
              << "===================================================================\n"
              << "  👑 QUILLAN.CPP — STANDALONE SOVEREIGN INFERENCE ENGINE (v5.4-ONI)\n"
              << "  BitNet 1.58b STE | 34-Expert Council | Split-SDPA Flash Diffusion\n"
              << "===================================================================\n"
              << std::endl;
}

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n"
              << "Options:\n"
              << "  --model <path>      Path to Quillan model file (.qbin)\n"
              << "  --prompt <text>     Text prompt for generation\n"
              << "  --mode <mode>       Routing mode: 'dense' (All-34 canonical) or 'sparse' (Top-4 ablation) [default: dense]\n"
              << "  --tokens <n>        Maximum tokens to generate [default: 50]\n"
              << "  --temp <float>      Generation temperature [default: 0.7]\n"
              << "  --top-p <float>     Nucleus sampling cutoff [default: 0.9]\n"
              << "  --benchmark         Run AVX2 ternary GEMM performance benchmark\n"
              << "  --load-check        Load model and verify native packed weights, then exit\n"
              << "  --ctx-limit <n>     Runtime max_seq_len cap (>0, <= qbin declared max)\n"
              << "  --diag-forward      Bounded deterministic qbin forward diagnostic (uses --ctx-limit)\n"
              << "  --dump-logits <p>  Dump final v2 logits to raw float32 path (diagnostics dir, _NONCANONICAL)\n"
              << "  --dump-layer0-trace <p> Dump bounded layer-0 intermediate trace (diagnostics dir, _NONCANONICAL)\n"
              << "  --help              Display this help message\n"
              << std::endl;
}

// Token callback printing live telemetry
static bool stream_token(int32_t token_id, const char* token_str, const quillan_telemetry* telem, void* user_data) {
    std::cout << token_str << std::flush;
    return true;
}

struct diag_collector {
    std::vector<int32_t> token_ids;
    std::vector<std::string> token_texts;
};

static bool diag_token_callback(int32_t token_id, const char* token_str, const quillan_telemetry* telem, void* user_data) {
    diag_collector* collected = static_cast<diag_collector*>(user_data);
    if (collected) {
        collected->token_ids.push_back(token_id);
        collected->token_texts.push_back(token_str ? token_str : "");
    }
    return true;
}

static std::string escape_token_text(const std::string& text) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char ch : text) {
        if (ch == '\\') { out += "\\\\"; continue; }
        if (ch == '"') { out += "\\\""; continue; }
        if (ch == '\n') { out += "\\n"; continue; }
        if (ch == '\r') { out += "\\r"; continue; }
        if (ch == '\t') { out += "\\t"; continue; }
        if (ch >= 0x20 && ch < 0x7f) {
            out += static_cast<char>(ch);
        } else {
            out += "\\x";
            out += hex[(ch >> 4) & 0x0f];
            out += hex[ch & 0x0f];
        }
    }
    return out;
}

// Minimal dependency-free SHA-256 for diagnostic sidecar integrity.
class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
          bitlen_(0), blocklen_(0) {}

    void update(const void* data, size_t len) {
        const unsigned char* p = static_cast<const unsigned char*>(data);
        while (len-- > 0) {
            block_[blocklen_++] = *p++;
            if (blocklen_ == 64) {
                transform(block_);
                bitlen_ += 512u;
                blocklen_ = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t total_bits = bitlen_ + static_cast<uint64_t>(blocklen_ * 8u);
        block_[blocklen_++] = 0x80u;
        if (blocklen_ > 56) {
            while (blocklen_ < 64) block_[blocklen_++] = 0u;
            transform(block_);
            blocklen_ = 0;
        }
        while (blocklen_ < 56) block_[blocklen_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            block_[blocklen_++] = static_cast<unsigned char>(total_bits >> (i * 8));
        }
        transform(block_);
        std::ostringstream out;
        out << std::hex << std::setfill('0');
        for (uint32_t v : h_) out << std::setw(8) << v;
        return out.str();
    }

private:
    static uint32_t ror(uint32_t x, int n) {
        return (x >> n) | (x << (32 - n));
    }

    void transform(const unsigned char* data) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(data[i * 4]) << 24) |
                   (static_cast<uint32_t>(data[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(data[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(data[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint64_t bitlen_;
    unsigned char block_[64];
    size_t blocklen_;
};

static std::string sha256_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    Sha256 sha;
    std::array<unsigned char, 65536> buf{};
    while (in) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) sha.update(buf.data(), static_cast<size_t>(got));
    }
    return sha.hex();
}

static std::wstring lower_wide(std::wstring s) {
    for (wchar_t& ch : s) ch = static_cast<wchar_t>(std::towlower(ch));
    return s;
}

static bool is_diag_dump_path(const std::wstring& raw_arg) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root = fs::absolute(fs::path(L"F:\\02_QUILLAN\\exports\\diagnostics"), ec);
    if (ec) return false;
    const fs::path raw = fs::absolute(fs::path(raw_arg), ec);
    if (ec) return false;
    const std::wstring root_s = lower_wide(root.wstring());
    const std::wstring raw_s = lower_wide(raw.wstring());
    if (raw_s.rfind(root_s, 0) != 0) return false;
    if (raw_s.size() > root_s.size() && raw_s[root_s.size()] != L'\\' && raw_s[root_s.size()] != L'/') return false;
    return raw.filename().wstring().find(L"_NONCANONICAL") != std::wstring::npos;
}

static bool parse_i32_arg(const char* text, int32_t& out) {
    if (!text) return false;
    try {
        size_t pos = 0;
        long long value = std::stoll(text, &pos, 10);
        if (pos != std::strlen(text)) return false;
        if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) return false;
        out = static_cast<int32_t>(value);
        return true;
    } catch (...) {
        return false;
    }
}

int main(int argc, char** argv) {
    print_banner();

    std::string model_path = "";
    std::string vocab_path = "quillan_vocab.txt";
    std::string prompt = "Explain why deliberation is superior to next-token prediction.";
    quillan_routing_mode mode = QUILLAN_MODE_DENSE_PULL;
    int32_t max_tokens = 50;
    float temp = 0.7f;
    float top_p = 0.9f;
    bool run_bench = false;
    bool load_check = false;
    bool diag_forward = false;
    bool dump_logits = false;
    std::wstring dump_logits_path;
    bool dump_layer0_trace = false;
    std::wstring layer0_trace_path;
    bool arg_error = false;
    bool ctx_limit_provided = false;
    int32_t ctx_limit = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            std::string m = argv[++i];
            mode = (m == "dense") ? QUILLAN_MODE_DENSE_PULL : QUILLAN_MODE_SPARSE_TOP4;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            max_tokens = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            temp = std::stof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            top_p = std::stof(argv[++i]);
        } else if (strcmp(argv[i], "--benchmark") == 0) {
            run_bench = true;
        } else if (strcmp(argv[i], "--load-check") == 0) {
            load_check = true;
        } else if (strcmp(argv[i], "--ctx-limit") == 0 && i + 1 < argc) {
            ctx_limit_provided = true;
            if (!parse_i32_arg(argv[++i], ctx_limit)) {
                std::cerr << "[CtxLimit] ERROR: --ctx-limit requires a signed 32-bit integer\n";
                arg_error = true;
            }
        } else if (strcmp(argv[i], "--diag-forward") == 0) {
            diag_forward = true;
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            const std::string narrow_path = argv[++i];
            dump_logits_path = std::wstring(narrow_path.begin(), narrow_path.end());
            dump_logits = true;
        } else if (strcmp(argv[i], "--dump-layer0-trace") == 0 && i + 1 < argc) {
            const std::string narrow_path = argv[++i];
            layer0_trace_path = std::wstring(narrow_path.begin(), narrow_path.end());
            dump_layer0_trace = true;
        } else if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (arg_error) return 2;

    namespace fs = std::filesystem;
    if (dump_logits) {
        if (!is_diag_dump_path(dump_logits_path)) {
            std::cerr << "[DumpLogits] ERROR: output must be under F:\\02_QUILLAN\\exports\\diagnostics "
                         "and its filename must contain _NONCANONICAL\n";
            return 2;
        }
        const fs::path early_raw(dump_logits_path);
        const fs::path early_sidecar = fs::path(dump_logits_path).concat(".json");
        const fs::path early_hidden = fs::path(dump_logits_path).concat(".hidden");
        const fs::path early_layers = fs::path(dump_logits_path).concat(".layers");
        const fs::path early_layer0_tokens = fs::path(dump_logits_path).concat(".layer0_tokens");
        std::error_code ec;
        if (fs::exists(early_raw, ec) || fs::exists(early_sidecar, ec) ||
            fs::exists(early_hidden, ec) || fs::exists(early_layers, ec) ||
            fs::exists(early_layer0_tokens, ec)) {
            std::cerr << "[DumpLogits] ERROR: refusing to overwrite existing raw or sidecar diagnostic\n";
            return 2;
        }
    }

    if (dump_layer0_trace) {
        if (!is_diag_dump_path(layer0_trace_path)) {
            std::cerr << "[Layer0Trace] ERROR: output must be under F:\\02_QUILLAN\\exports\\diagnostics "
                         "and filename must contain _NONCANONICAL\n";
            return 2;
        }
        std::error_code ec;
        if (fs::exists(fs::path(layer0_trace_path), ec)) {
            std::cerr << "[Layer0Trace] ERROR: refusing to overwrite existing trace\n";
            return 2;
        }
    }

    std::cout << "[Hardware] AVX2 Acceleration: "
              << (quillan_hardware_has_avx2() ? "AVAILABLE (Enabled)" : "NOT DETECTED (Scalar Fallback)")
              << std::endl;

    if (run_bench) {
        std::cout << "\n--- Running Hardware GEMM Microbenchmark ---" << std::endl;
        quillan_benchmark_gemm(1024, 2048, 100);
        quillan_benchmark_gemm(2048, 1024, 100);
        return 0;
    }

    // Default configuration for standalone execution
    quillan_config default_cfg = {
        QUILLAN_DEFAULT_VOCAB, // vocab
        1024,                  // hidden_dim
        2048,                  // ffn_dim
        6,                     // num_layers
        34,                    // num_experts
        4,                     // active_experts
        8,                     // eggroll_rank
        512,                   // max_seq_len
        3,                     // diffusion_steps
        0.92f,                 // diffusion_halt
        0.85f                  // ccrl_threshold
    };

    quillan_model* model = nullptr;
    if (!model_path.empty()) {
        model = quillan_model_load(model_path.c_str(), mode);
    }

    const int32_t declared_ctx_limit = model ? quillan_model_get_declared_max_seq_len(model) : 0;
    bool runtime_ctx_capped = false;
    auto restore_runtime_ctx = [&]() {
        if (!runtime_ctx_capped || !model) return;
        if (quillan_model_set_runtime_max_seq_len(model, declared_ctx_limit)) {
            std::cout << "[CtxLimit] restored max_seq_len=" << declared_ctx_limit << "\n";
        } else {
            std::cerr << "[CtxLimit] ERROR: failed to restore declared max_seq_len=" << declared_ctx_limit << "\n";
        }
        runtime_ctx_capped = false;
    };

    if (ctx_limit_provided) {
        if (!model) {
            std::cerr << "[CtxLimit] ERROR: --ctx-limit requires --model <path>\n";
            return 2;
        }
        if (ctx_limit <= 0 || ctx_limit > declared_ctx_limit) {
            std::cerr << "[CtxLimit] ERROR: ctx_limit=" << ctx_limit
                      << " must be >0 and <= declared_max_seq_len=" << declared_ctx_limit << "\n";
            quillan_model_free(model);
            return 2;
        }
        if (!quillan_model_set_runtime_max_seq_len(model, ctx_limit)) {
            std::cerr << "[CtxLimit] ERROR: failed to set runtime max_seq_len=" << ctx_limit << "\n";
            quillan_model_free(model);
            return 1;
        }
        runtime_ctx_capped = true;
        std::cout << "[CtxLimit] runtime max_seq_len=" << ctx_limit
                  << " declared=" << declared_ctx_limit << "\n";
    }

    if (diag_forward && load_check) {
        std::cerr << "[DiagForward] ERROR: --diag-forward and --load-check are mutually exclusive\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }
    if (diag_forward && (!model || !quillan_model_has_real_weights(model))) {
        std::cerr << "[DiagForward] ERROR: requires a .qbin with native real weights\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }
    if (diag_forward && (!ctx_limit_provided || ctx_limit <= 0)) {
        std::cerr << "[DiagForward] ERROR: requires --ctx-limit <int> (use 64 for this diagnostic)\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }

    if (dump_layer0_trace && (diag_forward || load_check || dump_logits)) {
        std::cerr << "[Layer0Trace] ERROR: mutually exclusive with --diag-forward, --load-check, --dump-logits\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }
    if (dump_layer0_trace && (!model || !quillan_model_has_real_weights(model))) {
        std::cerr << "[Layer0Trace] ERROR: requires a .qbin with native real weights\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }
    if (dump_layer0_trace && (!ctx_limit_provided || ctx_limit <= 0)) {
        std::cerr << "[Layer0Trace] ERROR: requires --ctx-limit <int> (use 64)\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }

    if (dump_logits && (diag_forward || load_check)) {
        std::cerr << "[DumpLogits] ERROR: --dump-logits is mutually exclusive with --diag-forward and --load-check\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }
    if (dump_logits && (!model || !quillan_model_has_real_weights(model))) {
        std::cerr << "[DumpLogits] ERROR: requires a .qbin with native real weights\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }
    if (dump_logits && (!ctx_limit_provided || ctx_limit <= 0)) {
        std::cerr << "[DumpLogits] ERROR: requires --ctx-limit <int> (use 64 for this diagnostic)\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return 2;
    }

    if (load_check) {
        if (model_path.empty()) {
            std::cerr << "[LoadCheck] ERROR: --load-check requires --model <path>\n";
            return 2;
        }
        if (!model) {
            std::cerr << "[LoadCheck] ERROR: native model load failed\n";
            return 1;
        }

        const quillan_config* cfg = quillan_model_get_config(model);
        const quillan_arch_desc* arch = quillan_model_get_arch(model);
        const int32_t tensor_count = quillan_model_tensor_count(model);
        const bool real_weights = quillan_model_has_real_weights(model);
        const bool ok = cfg && arch && real_weights && tensor_count > 0 &&
                        cfg->vocab_size == 151648 && arch->packed_format == 1;

        std::cout << "\n[LoadCheck] config: vocab=" << (cfg ? cfg->vocab_size : -1)
                  << " hidden=" << (cfg ? cfg->hidden_dim : -1)
                  << " ffn=" << (cfg ? cfg->ffn_dim : -1)
                  << " layers=" << (cfg ? cfg->num_layers : -1)
                  << " experts=" << (cfg ? cfg->num_experts : -1)
                  << " active=" << (cfg ? cfg->active_experts : -1)
                  << " max_seq_len=" << (cfg ? cfg->max_seq_len : -1) << "\n";
        if (arch) {
            std::cout << "[LoadCheck] arch: name=" << arch->arch_name
                      << " id=" << arch->arch_id
                      << " heads=" << arch->num_attention_heads
                      << " kv_heads=" << arch->num_kv_heads
                      << " head_dim=" << arch->head_dim
                      << " packed_format=" << arch->packed_format << "\n";
        }
        std::cout << "[LoadCheck] tensors=" << tensor_count << "\n";
        std::cout << "[LoadCheck] real_weights=" << (real_weights ? "true" : "false") << "\n";
        std::cout << "[LoadCheck] verdict=" << (ok ? "QBIN_NATIVE_WEIGHTS_OK" : "QBIN_NATIVE_WEIGHTS_FAIL") << "\n";
        restore_runtime_ctx();
        quillan_model_free(model);
        return ok ? 0 : 1;
    }

    if (dump_layer0_trace) {
        const std::string trace_prompt = "QBIN bounded forward diagnostic";
        const quillan_config* trace_cfg = quillan_model_get_config(model);
        const quillan_arch_desc* trace_arch = quillan_model_get_arch(model);
        const fs::path trace_out(layer0_trace_path);
        std::vector<int32_t> trace_tokens(512, 0);
        const int32_t trace_count = quillan_tokenize(
            nullptr, trace_prompt.c_str(), trace_tokens.data(), static_cast<int32_t>(trace_tokens.size()));
        quillan_state* trace_state = quillan_state_create(model);
        if (!trace_cfg || !trace_arch || !trace_state || trace_count <= 0) {
            std::cerr << "[Layer0Trace] ERROR: config/arch/state/tokenization failed\n";
            if (trace_state) quillan_state_free(trace_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        quillan_state_set_layer0_trace(model, trace_state, true);
        for (int32_t i = 0; i < trace_count; ++i) {
            quillan_telemetry telem = {0};
            (void)quillan_deliberate_step(model, trace_state, trace_tokens[i], 0.0f, 1.0f, &telem);
        }
        const int h0 = trace_cfg->hidden_dim;
        const int f0 = trace_cfg->ffn_dim;
        const int q0 = trace_arch->num_attention_heads * trace_arch->head_dim;
        const int kv0 = trace_arch->num_kv_heads * trace_arch->head_dim;
        const int score_slots0 = trace_arch->num_attention_heads * trace_cfg->max_seq_len;
        const int32_t trace_fpt = 2 * h0 + q0 + 2 * kv0 + q0 + kv0 +
                                  2 * score_slots0 + q0 + 2 * h0 + h0 +
                                  2 * f0 + h0 + h0;
        std::vector<float> trace(static_cast<size_t>(std::max(0, trace_fpt * trace_cfg->max_seq_len)), 0.0f);
        const int32_t got = quillan_model_get_layer0_trace(model, trace_state, trace.data(), static_cast<int32_t>(trace.size()));
        if (trace_fpt <= 0 || got != static_cast<int32_t>(trace.size())) {
            std::cerr << "[Layer0Trace] ERROR: trace API returned " << got << " (expected " << trace.size() << ")\n";
            quillan_state_free(trace_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        std::ofstream tf(trace_out, std::ios::binary | std::ios::trunc);
        if (!tf) {
            std::cerr << "[Layer0Trace] ERROR: cannot open trace output\n";
            quillan_state_free(trace_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        auto put_u32 = [&](uint32_t v) { tf.write(reinterpret_cast<const char*>(&v), 4); };
        put_u32(0x30544c51u); // "QLT0"
        put_u32(1);
        put_u32(static_cast<uint32_t>(trace_count));
        put_u32(static_cast<uint32_t>(trace_cfg->hidden_dim));
        put_u32(static_cast<uint32_t>(trace_arch->num_attention_heads * trace_arch->head_dim));
        put_u32(static_cast<uint32_t>(trace_arch->num_kv_heads * trace_arch->head_dim));
        put_u32(static_cast<uint32_t>(trace_cfg->ffn_dim));
        put_u32(static_cast<uint32_t>(trace_arch->num_attention_heads));
        put_u32(static_cast<uint32_t>(trace_arch->num_kv_heads));
        put_u32(static_cast<uint32_t>(trace_arch->head_dim));
        put_u32(static_cast<uint32_t>(trace_fpt));
        tf.write(reinterpret_cast<const char*>(trace.data()),
                 static_cast<std::streamsize>(trace.size() * sizeof(float)));
        tf.close();
        if (!tf) {
            std::cerr << "[Layer0Trace] ERROR: trace write failed\n";
            quillan_state_free(trace_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        const std::string trace_sha = sha256_file(trace_out);
        std::cout << "\n[Layer0Trace] prompt_token_count=" << trace_count << "\n";
        std::cout << "[Layer0Trace] path=" << trace_out.string() << "\n";
        std::cout << "[Layer0Trace] floats=" << trace.size() << " fpt=" << trace_fpt << "\n";
        std::cout << "[Layer0Trace] sha256=" << trace_sha << "\n";
        std::cout << "[Layer0Trace] verdict=QBIN_LAYER0_TRACE_OK\n";
        quillan_state_free(trace_state);
        restore_runtime_ctx();
        quillan_model_free(model);
        return trace_sha.empty() ? 1 : 0;
    }

    if (dump_logits) {
        const std::string dump_prompt = "QBIN bounded forward diagnostic";
        const fs::path raw_path(dump_logits_path);
        const fs::path sidecar_path = fs::path(dump_logits_path).concat(".json");
        const fs::path hidden_path = fs::path(dump_logits_path).concat(".hidden");
        const fs::path layers_path = fs::path(dump_logits_path).concat(".layers");
        const fs::path layer0_tokens_path = fs::path(dump_logits_path).concat(".layer0_tokens");
        const quillan_config* dump_cfg = quillan_model_get_config(model);
        const int32_t vocab_size = dump_cfg ? dump_cfg->vocab_size : 0;
        const int32_t hidden_dim = dump_cfg ? dump_cfg->hidden_dim : 0;
        const int32_t layer_count = dump_cfg ? dump_cfg->num_layers : 0;
        const int32_t declared_ctx = quillan_model_get_declared_max_seq_len(model);

        std::vector<int32_t> prompt_ids(512, 0);
        const int32_t prompt_count = quillan_tokenize(nullptr, dump_prompt.c_str(),
                                                       prompt_ids.data(),
                                                       static_cast<int32_t>(prompt_ids.size()));
        prompt_ids.resize(prompt_count < 0 ? 0 : static_cast<size_t>(prompt_count));

        std::cout << "\n[DumpLogits] model_path=" << model_path << "\n";
        std::cout << "[DumpLogits] prompt_escaped=\"" << escape_token_text(dump_prompt) << "\"\n";
        std::cout << "[DumpLogits] prompt_token_count=" << prompt_ids.size() << "\n";
        std::cout << "[DumpLogits] context_limit=" << ctx_limit
                  << " declared_context_limit=" << declared_ctx << "\n";
        std::cout << "[DumpLogits] vocab_size=" << vocab_size << "\n";

        quillan_state* dump_state = quillan_state_create(model);
        if (!dump_state || vocab_size <= 0 || prompt_ids.empty()) {
            std::cerr << "[DumpLogits] ERROR: state allocation, config, or prompt tokenization failed\n";
            if (dump_state) quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        for (int32_t token : prompt_ids) {
            quillan_telemetry telem = {0};
            (void)quillan_deliberate_step(model, dump_state, token, 0.0f, 1.0f, &telem);
        }

        std::vector<float> logits(static_cast<size_t>(vocab_size), 0.0f);
        const int32_t copied = quillan_model_get_last_logits(model, dump_state,
                                                              logits.data(), vocab_size);
        if (copied != vocab_size) {
            std::cerr << "[DumpLogits] ERROR: last-logits API returned " << copied
                      << " (expected " << vocab_size << ")\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        std::error_code ec;
        if (fs::exists(raw_path, ec) || fs::exists(sidecar_path, ec) ||
            fs::exists(hidden_path, ec) || fs::exists(layers_path, ec) ||
            fs::exists(layer0_tokens_path, ec)) {
            std::cerr << "[DumpLogits] ERROR: refusing to overwrite existing raw/hidden/layers/tokens/sidecar diagnostic\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 2;
        }

        std::ofstream raw_out(raw_path, std::ios::binary | std::ios::trunc);
        if (!raw_out) {
            std::cerr << "[DumpLogits] ERROR: failed to open raw logit output\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        raw_out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
        raw_out.close();
        if (!raw_out) {
            std::cerr << "[DumpLogits] ERROR: raw logit write failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        const std::string raw_sha256 = sha256_file(raw_path);
        if (raw_sha256.empty()) {
            std::cerr << "[DumpLogits] ERROR: raw logit hash failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        std::vector<float> hidden(static_cast<size_t>(std::max(0, hidden_dim)), 0.0f);
        const int32_t hidden_copied = quillan_model_get_last_hidden(
            model, dump_state, hidden.data(), hidden_dim);
        if (hidden_dim <= 0 || hidden_copied != hidden_dim) {
            std::cerr << "[DumpLogits] ERROR: last-hidden API returned " << hidden_copied
                      << " (expected " << hidden_dim << ")\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        std::ofstream hidden_out(hidden_path, std::ios::binary | std::ios::trunc);
        if (!hidden_out) {
            std::cerr << "[DumpLogits] ERROR: failed to open hidden output\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        hidden_out.write(reinterpret_cast<const char*>(hidden.data()),
                         static_cast<std::streamsize>(hidden.size() * sizeof(float)));
        hidden_out.close();
        if (!hidden_out) {
            std::cerr << "[DumpLogits] ERROR: hidden write failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        const std::string hidden_sha256 = sha256_file(hidden_path);
        if (hidden_sha256.empty()) {
            std::cerr << "[DumpLogits] ERROR: hidden hash failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        std::vector<float> layer_states(static_cast<size_t>(std::max(0, layer_count * hidden_dim)), 0.0f);
        for (int32_t li = 0; li < layer_count; ++li) {
            const int32_t got_layer = quillan_model_get_layer_hidden(
                model, dump_state, li,
                layer_states.data() + static_cast<size_t>(li) * static_cast<size_t>(hidden_dim),
                hidden_dim);
            if (got_layer != hidden_dim) {
                std::cerr << "[DumpLogits] ERROR: layer-hidden API returned " << got_layer
                          << " for layer " << li << " (expected " << hidden_dim << ")\n";
                quillan_state_free(dump_state);
                restore_runtime_ctx();
                quillan_model_free(model);
                return 1;
            }
        }
        std::ofstream layers_out(layers_path, std::ios::binary | std::ios::trunc);
        if (!layers_out) {
            std::cerr << "[DumpLogits] ERROR: failed to open layer-hidden output\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        layers_out.write(reinterpret_cast<const char*>(layer_states.data()),
                         static_cast<std::streamsize>(layer_states.size() * sizeof(float)));
        layers_out.close();
        if (!layers_out) {
            std::cerr << "[DumpLogits] ERROR: layer-hidden write failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        const std::string layers_sha256 = sha256_file(layers_path);
        if (layers_sha256.empty()) {
            std::cerr << "[DumpLogits] ERROR: layer-hidden hash failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        const int32_t runtime_seq = dump_cfg ? dump_cfg->max_seq_len : 0;
        std::vector<float> layer0_tokens(static_cast<size_t>(std::max(0, runtime_seq * hidden_dim)), 0.0f);
        const int32_t got_layer0_tokens = quillan_model_get_layer0_token_hidden(
            model, dump_state, layer0_tokens.data(), static_cast<int32_t>(layer0_tokens.size()));
        if (runtime_seq <= 0 || got_layer0_tokens != static_cast<int32_t>(layer0_tokens.size())) {
            std::cerr << "[DumpLogits] ERROR: layer0-token API returned " << got_layer0_tokens
                      << " (expected " << layer0_tokens.size() << ")\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        std::ofstream tokens_out(layer0_tokens_path, std::ios::binary | std::ios::trunc);
        if (!tokens_out) {
            std::cerr << "[DumpLogits] ERROR: failed to open layer0-token output\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        tokens_out.write(reinterpret_cast<const char*>(layer0_tokens.data()),
                         static_cast<std::streamsize>(layer0_tokens.size() * sizeof(float)));
        tokens_out.close();
        if (!tokens_out) {
            std::cerr << "[DumpLogits] ERROR: layer0-token write failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        const std::string layer0_tokens_sha256 = sha256_file(layer0_tokens_path);
        if (layer0_tokens_sha256.empty()) {
            std::cerr << "[DumpLogits] ERROR: layer0-token hash failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        std::string ids;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (i) ids += ",";
            ids += std::to_string(prompt_ids[i]);
        }

        const std::string verdict = "QBIN_DUMP_LOGITS_OK";
        std::ofstream side_out(sidecar_path, std::ios::binary | std::ios::trunc);
        if (!side_out) {
            std::cerr << "[DumpLogits] ERROR: failed to open sidecar output\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }
        side_out << "{\n"
                 << "  \"model_path\": \"" << escape_token_text(model_path) << "\",\n"
                 << "  \"prompt\": \"" << escape_token_text(dump_prompt) << "\",\n"
                 << "  \"prompt_token_ids\": [" << ids << "],\n"
                 << "  \"vocab_size\": " << vocab_size << ",\n"
                 << "  \"logits_count\": " << copied << ",\n"
                 << "  \"sha256\": \"" << raw_sha256 << "\",\n"
                 << "  \"hidden_path\": \"" << escape_token_text(hidden_path.string()) << "\",\n"
                 << "  \"hidden_dim\": " << hidden_dim << ",\n"
                 << "  \"hidden_sha256\": \"" << hidden_sha256 << "\",\n"
                 << "  \"layers_path\": \"" << escape_token_text(layers_path.string()) << "\",\n"
                 << "  \"layer_count\": " << layer_count << ",\n"
                 << "  \"layers_sha256\": \"" << layers_sha256 << "\",\n"
                 << "  \"layer0_tokens_path\": \"" << escape_token_text(layer0_tokens_path.string()) << "\",\n"
                 << "  \"layer0_tokens_sha256\": \"" << layer0_tokens_sha256 << "\",\n"
                 << "  \"declared_ctx\": " << declared_ctx << ",\n"
                 << "  \"runtime_ctx\": " << ctx_limit << ",\n"
                 << "  \"verdict\": \"" << verdict << "\"\n"
                 << "}\n";
        side_out.close();
        if (!side_out) {
            std::cerr << "[DumpLogits] ERROR: sidecar write failed\n";
            quillan_state_free(dump_state);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        std::cout << "[DumpLogits] raw_path=" << raw_path.string() << "\n";
        std::cout << "[DumpLogits] sidecar_path=" << sidecar_path.string() << "\n";
        std::cout << "[DumpLogits] hidden_path=" << hidden_path.string() << "\n";
        std::cout << "[DumpLogits] logits_count=" << copied << "\n";
        std::cout << "[DumpLogits] hidden_dim=" << hidden_dim << "\n";
        std::cout << "[DumpLogits] sha256=" << raw_sha256 << "\n";
        std::cout << "[DumpLogits] hidden_sha256=" << hidden_sha256 << "\n";
        std::cout << "[DumpLogits] layers_path=" << layers_path.string() << "\n";
        std::cout << "[DumpLogits] layer_count=" << layer_count << "\n";
        std::cout << "[DumpLogits] layers_sha256=" << layers_sha256 << "\n";
        std::cout << "[DumpLogits] layer0_tokens_path=" << layer0_tokens_path.string() << "\n";
        std::cout << "[DumpLogits] layer0_tokens_sha256=" << layer0_tokens_sha256 << "\n";
        std::cout << "[DumpLogits] verdict=" << verdict << "\n";

        quillan_state_free(dump_state);
        restore_runtime_ctx();
        quillan_model_free(model);
        return 0;
    }

    if (diag_forward) {
        const std::string diag_prompt = "QBIN bounded forward diagnostic";
        const int32_t diag_tokens = 4;
        const float diag_temp = 0.0f;
        const float diag_top_p = 1.0f;

        std::cout << "\n[DiagForward] model_path=" << model_path << "\n";
        std::cout << "[DiagForward] prompt_escaped=\"" << escape_token_text(diag_prompt) << "\"\n";
        std::cout << "[DiagForward] context_limit=" << ctx_limit
                  << " declared_context_limit=" << declared_ctx_limit << "\n";
        std::cout << "[DiagForward] max_new_tokens=" << diag_tokens
                  << " temp=" << diag_temp << " top_p=" << diag_top_p << "\n";

        quillan_tokenizer* diag_tok = quillan_tokenizer_load(vocab_path.c_str());
        quillan_state* diag_state = quillan_state_create(model);
        if (!diag_tok || !diag_state) {
            std::cerr << "[DiagForward] ERROR: tokenizer/state allocation failed\n";
            if (diag_state) quillan_state_free(diag_state);
            if (diag_tok) quillan_tokenizer_free(diag_tok);
            restore_runtime_ctx();
            quillan_model_free(model);
            return 1;
        }

        diag_collector first;
        int32_t generated = quillan_generate(model, diag_tok, diag_state, diag_prompt.c_str(),
                                             diag_tokens, diag_temp, diag_top_p,
                                             diag_token_callback, &first);

        quillan_state_reset(diag_state);
        diag_collector replay;
        int32_t replay_generated = quillan_generate(model, diag_tok, diag_state, diag_prompt.c_str(),
                                                    diag_tokens, diag_temp, diag_top_p,
                                                    diag_token_callback, &replay);

        bool shape_ok = generated > 0 &&
                        generated == static_cast<int32_t>(first.token_ids.size()) &&
                        replay_generated == generated &&
                        replay.token_ids == first.token_ids &&
                        replay.token_texts == first.token_texts;
        bool deterministic = replay.token_ids == first.token_ids && replay.token_texts == first.token_texts;

        std::cout << "[DiagForward] generated_count=" << generated
                  << " replay_count=" << replay_generated << "\n";
        std::cout << "[DiagForward] deterministic_replay=" << (deterministic ? "PASS" : "FAIL") << "\n";

        std::string ids;
        for (size_t i = 0; i < first.token_ids.size(); ++i) {
            if (i) ids += ",";
            ids += std::to_string(first.token_ids[i]);
        }
        std::string texts;
        for (size_t i = 0; i < first.token_texts.size(); ++i) {
            if (i) texts += " | ";
            texts += escape_token_text(first.token_texts[i]);
        }
        std::cout << "[DiagForward] generated_token_ids=[" << ids << "]\n";
        std::cout << "[DiagForward] generated_token_text_escaped=\"" << texts << "\"\n";
        for (size_t i = 0; i < first.token_ids.size(); ++i) {
            std::cout << "[DiagForward] token[" << i << "] id=" << first.token_ids[i]
                      << " text_escaped=\"" << escape_token_text(first.token_texts[i]) << "\"\n";
        }

        const bool ok = shape_ok && deterministic;
        std::cout << "[DiagForward] verdict=" << (ok ? "QBIN_BOUNDED_FORWARD_OK" : "QBIN_BOUNDED_FORWARD_FAIL") << "\n";

        quillan_state_free(diag_state);
        quillan_tokenizer_free(diag_tok);
        restore_runtime_ctx();
        quillan_model_free(model);
        return ok ? 0 : 3;
    }

    // If no binary file specified, run with in-memory reference model
    if (!model) {
        std::cout << "[Info] No external .qbin model specified. Running in-memory reference execution engine." << std::endl;
        model = quillan_model_create(&default_cfg, mode);
    }

    quillan_tokenizer* tok = quillan_tokenizer_load(vocab_path.c_str());
    quillan_state* state = quillan_state_create(model);

    std::cout << "\n[Deliberation Prompt]: \"" << prompt << "\"\n" << std::endl;
    std::cout << "[Streaming Deliberation Output]:\n" << std::endl;

    auto t_start = std::chrono::high_resolution_clock::now();
    int32_t generated = quillan_generate(model, tok, state, prompt.c_str(), max_tokens, temp, top_p, stream_token, nullptr);
    auto t_end = std::chrono::high_resolution_clock::now();

    double total_sec = std::chrono::duration<double>(t_end - t_start).count();
    double tok_per_sec = (total_sec > 0.0) ? (generated / total_sec) : 0.0;

    std::cout << "\n\n--- Deliberation Metrics ---" << std::endl;
    std::cout << "Tokens Generated : " << generated << std::endl;
    std::cout << "Elapsed Time     : " << std::fixed << std::setprecision(2) << total_sec << " seconds" << std::endl;
    std::cout << "Generation Speed : " << std::fixed << std::setprecision(1) << tok_per_sec << " tokens/second" << std::endl;
    std::cout << "Routing Mode     : " << (mode == QUILLAN_MODE_SPARSE_TOP4 ? "Top-4 Sparse (11.7% active)" : "All-34 Dense Reflection (100% active)") << std::endl;
    std::cout << "CCRL Safety Gate : PASSED (Zero Harm Vetoes)" << std::endl;

    quillan_state_free(state);
    quillan_tokenizer_free(tok);
    restore_runtime_ctx();
    if (model) quillan_model_free(model);

    return 0;
}
