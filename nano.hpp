#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nano {
constexpr unsigned vocab_size = 262144;
constexpr unsigned hidden_dim = 3072;
constexpr unsigned batch_size = 256;
constexpr int max_context_tokens = 524288;
constexpr unsigned max_draft = 3;
class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Engine(const std::string &path, int capacity, const std::string &mtp_path = {});
    ~Engine();
    bool has_mtp() const;
    void reset();
#ifdef NANO_PARITY_PROBE
    void reset_with_zero_prefix_for_test(int position);
#endif
    // A step consumes the whole span, exposing logits for the last token only.
    void step(std::span<const int32_t> tokens);
    // Consumes n = embd.size() / hidden_dim precomputed input embeddings (e.g. vision patches).
    void step_embd(std::span<const float> embd);
    // MTP drafting (requires has_mtp() && position() > 0).
    // mtp_start flushes any pending accepted tokens plus first_token into the
    // MTP KV cache and returns draft logits for the next token.
    std::span<const float> mtp_start(int32_t first_token);
    // mtp_next advances the speculative MTP state by one drafted token.
    std::span<const float> mtp_next(int32_t draft_token);
    // Speculative trunk verification on 1..(max_draft+1) tokens without
    // committing GDP state yet; call commit(accept_count) afterwards.
    void verify(std::span<const int32_t> tokens);
    std::span<const float> verify_logits(size_t row) const;
    void commit(size_t accept_count);

    std::span<const float> logits() const;
    size_t position() const;
    size_t weights_bytes() const;
    size_t state_bytes() const;
    void save(std::span<std::byte> dest) const;
    void load(std::span<const std::byte> src, size_t position);
};
}
