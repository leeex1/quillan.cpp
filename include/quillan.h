// ============================================================================
// QUILLAN.CPP: STANDALONE C++17 INFERENCE ENGINE FOR QUILLAN-RONIN
// High-Performance 1.58-bit Ternary BitNet, 9-Vector Prism & Council MoE
// Header-Only Core API Definition
// Open Access under Apache-2.0 License
// ============================================================================

#ifndef QUILLAN_H
#define QUILLAN_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUILLAN_MAGIC 0x4E4C4C51 // "QLLN" in little-endian
#define QUILLAN_VERSION 1        // legacy header (config-only) -- still fully supported
#define QUILLAN_QBIN_VERSION 2   // v2: config + architecture descriptor + tensor section table
#define QUILLAN_DEFAULT_VOCAB 50257
#define QUILLAN_NUM_EXPERTS 34
#define QUILLAN_NUM_RAYS 9
#define QLLN_MAX_MOE_LAYERS 64
#define QLLN_NAME_LEN 64
#define QLLN_ARCH_NAME_LEN 64

// ---------------------------------------------------------------------------
// .qbin v2 on-disk protocol (little-endian, byte-packed structs)
//
//   [0]   uint32 magic      = QUILLAN_MAGIC (0x4E4C4C51)
//   [4]   uint32 version    = 1 (legacy) or 2 (this spec)
//   [8]   quillan_config    (44 bytes) -- identical to v1, so v1 readers still
//                                        parse the base config of a v2 file
//   [52]  quillan_arch_desc (372 bytes) -- v2 only
//   [424] uint32 section_count
//   [428] quillan_tensor_section[section_count] (104 bytes each)
//   [..]  tensor payload block (raw little-endian bytes, no padding)
//
// The v1 loader path is byte-for-byte unchanged: version==1 falls through to
// the original config-only behavior. Only version==2 activates real weights.
// ---------------------------------------------------------------------------

typedef enum {
    QLLN_ARCH_LEGACY_ONI      = 0,
    QLLN_ARCH_SOVEREIGN_MINI  = 1,
    QLLN_ARCH_SOVEREIGN_FLAGSHIP = 2,
    QLLN_ARCH_SOVEREIGN_DRAGON = 3,
    QLLN_ARCH_CUSTOM          = 0x7FFFFFFF
} quillan_arch_id;

typedef enum {
    QLLN_FMT_FP32_DENSE       = 0, // legacy dense fp32 sections (reserved)
    QLLN_FMT_PACKED_TERNARY_V1 = 1 // 2-bit uint8 q_packed + fp16 gamma + int8 embeddings
} quillan_packed_format;

typedef enum {
    QLLN_DT_F32 = 0,
    QLLN_DT_F16 = 1,
    QLLN_DT_I8  = 2,
    QLLN_DT_U8  = 3,
    QLLN_DT_I32 = 4
} quillan_dtype;

typedef enum {
    QLLN_FLAG_QKV_BIAS       = 1u,
    QLLN_FLAG_TIE_EMBEDDINGS = 2u,
    QLLN_FLAG_USE_RHT        = 4u
} quillan_arch_flags;

#pragma pack(push, 1)
typedef struct {
    int32_t arch_id;
    int32_t head_dim;
    int32_t num_attention_heads;
    int32_t num_kv_heads;
    int32_t num_moe_layers;
    int32_t num_planes_attn;
    int32_t num_planes_ffn;
    int32_t group_size;
    int32_t packed_format;
    int32_t flags;
    int32_t moe_layer_indices[QLLN_MAX_MOE_LAYERS]; // -1 padded
    float   rms_norm_eps;
    float   rope_theta;
    int32_t orig_max_pos;
    char    arch_name[QLLN_ARCH_NAME_LEN];
} quillan_arch_desc;

typedef struct {
    char     name[QLLN_NAME_LEN];  // exact packed-safetensors state_dict key
    uint32_t dtype;                // quillan_dtype
    uint32_t rank;
    int32_t  dims[4];              // row-major, unused dims = 0
    uint64_t offset;               // bytes from start of payload block
    uint64_t nbytes;
} quillan_tensor_section;
#pragma pack(pop)

// Execution routing modes
typedef enum {
    QUILLAN_MODE_SPARSE_TOP4 = 0, // 4 of 34 active (~11.7% parameters)
    QUILLAN_MODE_DENSE_PULL   = 1  // All 34 active (full reflection consensus)
} quillan_routing_mode;

// Configuration structure
typedef struct {
    int32_t vocab_size;
    int32_t hidden_dim;       // e.g. 1024 (Oni) or 2560 (Saturated)
    int32_t ffn_dim;          // e.g. 2048
    int32_t num_layers;       // e.g. 6 (Proof) or 12 (Flagship)
    int32_t num_experts;      // 34
    int32_t active_experts;   // 4 (sparse) or 34 (dense)
    int32_t eggroll_rank;     // 8 (Oni) or 24 (Saturated)
    int32_t max_seq_len;      // 512 or 1024
    int32_t diffusion_steps;  // Max Langevin steps (e.g. 3)
    float   diffusion_halt;   // Confidence exit threshold (0.92)
    float   ccrl_threshold;   // Bayesian safety veto threshold (0.85)
} quillan_config;

// Deliberation runtime diagnostics
typedef struct {
    float prism_rays[QUILLAN_NUM_RAYS];   // Activation norm per semantic ray
    int32_t active_experts[QUILLAN_NUM_EXPERTS]; // Indices of routed experts
    float expert_weights[QUILLAN_NUM_EXPERTS];  // Routing gate weights
    int32_t num_active_experts;
    int32_t diffusion_steps_taken;
    float confidence_score;
    float ccrl_score;
    bool ccrl_vetoed;
    double token_latency_ms;
} quillan_telemetry;

// Opaque handles
typedef struct quillan_model quillan_model;
typedef struct quillan_tokenizer quillan_tokenizer;
typedef struct quillan_state quillan_state;

// Callback for streaming generation
typedef bool (*quillan_token_callback)(int32_t token_id, const char* token_str, const quillan_telemetry* telem, void* user_data);

#if defined(_WIN32)
  #if defined(QUILLAN_BUILD_DLL)
    #define QUILLAN_API __declspec(dllexport)
  #elif defined(QUILLAN_USE_DLL)
    #define QUILLAN_API __declspec(dllimport)
  #else
    #define QUILLAN_API
  #endif
#else
  #define QUILLAN_API
#endif

// ----------------------------------------------------------------------------
// Public API Functions
// ----------------------------------------------------------------------------

// Model lifecycle
QUILLAN_API quillan_model* quillan_model_create(const quillan_config* config, quillan_routing_mode mode);
QUILLAN_API quillan_model* quillan_model_load(const char* model_path, quillan_routing_mode mode);
QUILLAN_API void quillan_model_free(quillan_model* model);
QUILLAN_API const quillan_config* quillan_model_get_config(const quillan_model* model);
QUILLAN_API int32_t quillan_model_get_declared_max_seq_len(const quillan_model* model);
QUILLAN_API bool quillan_model_set_runtime_max_seq_len(quillan_model* model, int32_t runtime_max_seq_len);

// v2 introspection (returns nullptr / 0 for legacy v1 models)
QUILLAN_API bool quillan_model_has_real_weights(const quillan_model* model);
QUILLAN_API const quillan_arch_desc* quillan_model_get_arch(const quillan_model* model);
QUILLAN_API int32_t quillan_model_tensor_count(const quillan_model* model);

// Tokenizer lifecycle
QUILLAN_API quillan_tokenizer* quillan_tokenizer_load(const char* vocab_path);
QUILLAN_API void quillan_tokenizer_free(quillan_tokenizer* tok);
QUILLAN_API int32_t quillan_tokenize(const quillan_tokenizer* tok, const char* text, int32_t* tokens, int32_t max_tokens);
QUILLAN_API int32_t quillan_detokenize(const quillan_tokenizer* tok, int32_t token, char* buf, int32_t max_len);

// Execution State & Deliberation
QUILLAN_API quillan_state* quillan_state_create(const quillan_model* model);
QUILLAN_API void quillan_state_reset(quillan_state* state);
QUILLAN_API void quillan_state_free(quillan_state* state);

// Enable bounded layer-0 intermediate capture before the next forward replay.
QUILLAN_API void quillan_state_set_layer0_trace(
    const quillan_model* model,
    quillan_state* state,
    bool enable
);

// Copy captured layer-0 trace. Returns float count on success, negative on error.
QUILLAN_API int32_t quillan_model_get_layer0_trace(
    const quillan_model* model,
    const quillan_state* state,
    float* out,
    int32_t cap
);

// Copy layer-0 post-residual hidden states for every consumed prompt token.
// Returns float count (runtime_max_seq_len * hidden_dim) on success.
QUILLAN_API int32_t quillan_model_get_layer0_token_hidden(
    const quillan_model* model,
    const quillan_state* state,
    float* out,
    int32_t cap
);

// Copy one per-layer post-residual hidden state produced by the most recent
// v2 native forward. Returns hidden_dim on success, or a negative error code:
// -1 invalid arguments, -2 no captured layer state, -3 capacity too small.
QUILLAN_API int32_t quillan_model_get_layer_hidden(
    const quillan_model* model,
    const quillan_state* state,
    int32_t layer,
    float* out,
    int32_t cap
);

// Copy the final post-norm hidden state produced by the most recent v2 native
// forward step. Returns hidden_dim on success, or a negative error code:
// -1 invalid arguments, -2 no native hidden state captured, -3 capacity too small.
QUILLAN_API int32_t quillan_model_get_last_hidden(
    const quillan_model* model,
    const quillan_state* state,
    float* out,
    int32_t cap
);

// Copy the final logits produced by the most recent v2 native forward step.
// Returns the logit count (vocab size) on success, or a negative error code:
// -1 invalid arguments, -2 no native logits captured, -3 output capacity too small.
QUILLAN_API int32_t quillan_model_get_last_logits(
    const quillan_model* model,
    const quillan_state* state,
    float* out,
    int32_t cap
);

// Single token deliberation step
QUILLAN_API int32_t quillan_deliberate_step(
    quillan_model* model,
    quillan_state* state,
    int32_t input_token,
    float temperature,
    float top_p,
    quillan_telemetry* out_telem
);

// High-level text generation
QUILLAN_API int32_t quillan_generate(
    quillan_model* model,
    const quillan_tokenizer* tok,
    quillan_state* state,
    const char* prompt,
    int32_t max_new_tokens,
    float temperature,
    float top_p,
    quillan_token_callback callback,
    void* user_data
);

// Hardware & Benchmark Telemetry
QUILLAN_API bool quillan_hardware_has_avx2(void);
QUILLAN_API void quillan_benchmark_gemm(int32_t rows, int32_t cols, int32_t iterations);

#ifdef __cplusplus
}
#endif

#endif // QUILLAN_H
