// Compare all float logits, not just text, after a lossless physical GGUF rewrite.
#include "llama.h"
#include "json.h"
extern "C" {
#include "hash/sha256/sha256.h"
}
#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef KOFF_TRACE_BACKEND_COMMIT
#error Build with the pinned CMake target
#endif

namespace {
void require(bool value, const char * message) { if (!value) throw std::runtime_error(message); }
struct FileCloser { void operator()(FILE * file) const noexcept { if (file) fclose(file); } };
using File = std::unique_ptr<FILE, FileCloser>;

std::string hash_file(const char * path) {
    File file(fopen(path, "rb"));
    require(bool(file), "cannot open parity input for hashing");
    sha256_t state;
    sha256_init(&state);
    std::array<unsigned char, 65536> buffer;
    size_t read;
    while ((read = fread(buffer.data(), 1, buffer.size(), file.get())) != 0) sha256_update(&state, buffer.data(), read);
    require(!ferror(file.get()), "cannot read parity input for hashing");
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    std::string hex;
    for (const auto byte : digest) {
        hex += "0123456789abcdef"[byte >> 4];
        hex += "0123456789abcdef"[byte & 15];
    }
    return hex;
}

struct Results { uint64_t steps = 0, values = 0; std::vector<llama_token> tokens; };
Results run(const char * path, FILE * reference, bool compare) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    require(bool(model), "cannot load parity model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 128; cp.n_ubatch = 128; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_F16; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), cp), llama_free);
    require(bool(context), "cannot create parity context");
    const auto * vocabulary = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocabulary);
    require(n_vocab > 0 && n_vocab <= 1000000, "invalid parity vocabulary size");
    std::vector<float> expected(n_vocab);
    Results result;
    for (const std::string prompt : {
            "Explain how rain forms in one short paragraph.",
            "Ответь одним словом: столица Франции?",
            "Return a JSON object with keys name, count and enabled."}) {
        llama_memory_clear(llama_get_memory(context.get()), true);
        std::vector<llama_token> tokens(128);
        const int count = llama_tokenize(vocabulary, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, true);
        require(count > 0 && count <= 128, "parity prompt tokenization failed");
        require(llama_decode(context.get(), llama_batch_get_one(tokens.data(), count)) == 0, "parity prompt decode failed");
        // Continue a fixed number of steps even if EOG is predicted: this is a numerical parity probe,
        // not an evaluation of answer quality or a user-visible text generation loop.
        for (int step = 0; step < 32; ++step) {
            const float * logits = llama_get_logits_ith(context.get(), -1);
            require(logits, "missing parity logits");
            if (compare) {
                require(fread(expected.data(), sizeof(float), n_vocab, reference) == static_cast<size_t>(n_vocab), "truncated parity reference");
                require(memcmp(expected.data(), logits, n_vocab * sizeof(float)) == 0, "logits differ after physical tensor placement");
            } else {
                require(fwrite(logits, sizeof(float), n_vocab, reference) == static_cast<size_t>(n_vocab), "cannot stream parity reference");
            }
            llama_token token = 0;
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[token]) token = i;
            result.tokens.push_back(token);
            ++result.steps; result.values += n_vocab;
            if (step < 31) require(llama_decode(context.get(), llama_batch_get_one(&token, 1)) == 0, "parity continuation decode failed");
        }
    }
    return result;
}
}

int main(int argc, char ** argv) try {
    require(argc == 4, "Usage: koffient-gguf-parity <original.gguf> <reordered.gguf> <new-result.json>");
    const auto source_sha = hash_file(argv[1]);
    const auto output_sha = hash_file(argv[2]);
    const auto executable_sha = hash_file("/proc/self/exe"); // tool targets Linux/WSL, not Android deployment
    const std::string temporary = std::string(argv[3]) + ".logits.tmp";
    File scratch(fopen(temporary.c_str(), "w+bx"));
    require(bool(scratch), "refusing existing/unwritable parity scratch file");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    const auto original = run(argv[1], scratch.get(), false);
    require(fflush(scratch.get()) == 0 && fseek(scratch.get(), 0, SEEK_SET) == 0, "cannot rewind parity reference");
    const auto moved = run(argv[2], scratch.get(), true);
    require(original.tokens == moved.tokens && original.values == moved.values, "greedy tokens/vocabulary differ");
    require(fgetc(scratch.get()) == EOF, "unused parity reference bytes");
    const auto source_after = hash_file(argv[1]);
    const auto output_after = hash_file(argv[2]);
    require(source_sha == source_after && output_sha == output_after, "parity inputs changed during comparison");
    scratch.reset();
    require(remove(temporary.c_str()) == 0, "cannot remove parity scratch file");
    const common_json result{{"ok", true}, {"backend", "CPU"}, {"fixtures", 3}, {"steps", moved.steps},
        {"source_sha256", source_sha}, {"output_sha256", output_sha}, {"source_sha256_after", source_after},
        {"output_sha256_after", output_after}, {"inputs_unchanged", true}, {"backend_commit", KOFF_TRACE_BACKEND_COMMIT},
        {"parity_binary_sha256", executable_sha},
        {"float_logits_compared", moved.values}, {"logits_bitwise_identical", true}, {"greedy_tokens_identical", true},
        {"n_ctx", 4096}, {"n_threads", 2}, {"type_k", "q8_0"}, {"type_v", "f16"}, {"flash_attention", false}};
    const auto json = result.dump(2) + "\n";
    File destination(fopen(argv[3], "wbx"));
    require(bool(destination), "refusing existing/unwritable parity result");
    require(fwrite(json.data(), 1, json.size(), destination.get()) == json.size() && fflush(destination.get()) == 0,
        "cannot write parity result");
    std::cout << json;
    return 0;
} catch (const std::exception & e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
}
