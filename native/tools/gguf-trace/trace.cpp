// Preparation-only CPU probe. Never linked into the Android runtime.
#include "llama.h"
#include "ggml.h"
#include "json.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef KOFF_TRACE_BACKEND_COMMIT
#error Build with the pinned CMake target
#endif

namespace {
struct Weight { uint32_t id; uint64_t bytes; std::string name; };
struct Node { uint32_t id; std::string name; std::string op; std::vector<uint32_t> parents, weights; };
struct Trace {
    std::vector<Weight> weights;
    std::map<std::string, const Weight *> by_name;
    std::vector<Node> nodes;
    std::unordered_map<const ggml_tensor *, uint32_t> registered;
    std::set<const ggml_tensor *> visiting;
    std::set<uint32_t> used;
    std::string failure;

    uint32_t visit(ggml_tensor * tensor) {
        if (const auto found = registered.find(tensor); found != registered.end()) return found->second;
        if (!visiting.insert(tensor).second) throw std::runtime_error("cycle in backend tensor graph");
        Node node{0, tensor->name, ggml_op_name(tensor->op), {}, {}};
        for (auto * source : tensor->src) {
            if (!source) continue;
            const auto weight = by_name.find(source->name);
            if (weight != by_name.end()) {
                if (ggml_nbytes(source) != weight->second->bytes) throw std::runtime_error("runtime weight size mismatch");
                node.weights.push_back(weight->second->id);
                used.insert(weight->second->id);
            } else {
                node.parents.push_back(visit(source));
            }
        }
        const auto unique = [](std::vector<uint32_t> & values) {
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()), values.end());
        };
        unique(node.parents); unique(node.weights);
        if (nodes.size() >= 100000) throw std::runtime_error("graph exceeds preparation limit");
        node.id = static_cast<uint32_t>(nodes.size() + 1);
        nodes.push_back(std::move(node));
        registered[tensor] = nodes.back().id;
        visiting.erase(tensor);
        return nodes.back().id;
    }
};

bool observe(ggml_tensor * tensor, bool ask, void * user) noexcept {
    auto & trace = *static_cast<Trace *>(user);
    if (!ask) return trace.failure.empty();
    try { if (trace.failure.empty()) trace.visit(tensor); }
    catch (const std::exception & e) { trace.failure = e.what(); }
    catch (...) { trace.failure = "unknown graph capture failure"; }
    return false; // no per-node tensor copies or synchronization; retain actual scheduled DAG dependencies
}
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main(int argc, char ** argv) try {
    require(argc == 4, "Usage: koffient-gguf-trace <model.gguf> <catalog.tsv> <new-trace.json>");
    std::ifstream existing(argv[3]); require(!existing.good(), "refusing to overwrite a graph trace");
    Trace trace;
    std::ifstream catalog(argv[2]); require(catalog.good(), "cannot open tensor inventory");
    std::set<uint32_t> ids;
    std::set<std::string> names;
    for (std::string line; std::getline(catalog, line);) {
        std::istringstream input(line); Weight weight{}; std::string extra;
        require(bool(input >> weight.id >> weight.bytes >> weight.name) && !(input >> extra), "malformed tensor inventory");
        require(weight.id > 0 && weight.bytes > 0 && ids.insert(weight.id).second && names.insert(weight.name).second,
            "duplicate or invalid tensor inventory");
        trace.weights.push_back(std::move(weight));
    }
    require(!trace.weights.empty(), "empty tensor inventory");
    for (const auto & weight : trace.weights) trace.by_name[weight.name] = &weight;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "cannot load source model on CPU");
    char architecture[64]{};
    require(llama_model_meta_val_str(model.get(), "general.architecture", architecture, sizeof architecture) > 0 &&
        std::string(architecture) == "granite", "trace supports only Granite");
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 128; cp.n_ubatch = 128;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = observe; cp.cb_eval_user_data = &trace;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), cp), llama_free);
    require(bool(context), "cannot create trace context");
    llama_token tokens[16];
    const auto * vocab = llama_model_get_vocab(model.get());
    const int count = llama_tokenize(vocab, "Hello", 5, tokens, 16, true, true);
    require(count > 0 && count <= 16, "trace fixture tokenization failed");
    require(llama_decode(context.get(), llama_batch_get_one(tokens, count)) == 0, "trace graph decode failed");
    require(trace.failure.empty(), trace.failure.c_str());
    require(trace.used.size() == trace.weights.size(), "trace did not consume every GGUF tensor");
    auto weights = common_json::array(), nodes = common_json::array();
    for (const auto & weight : trace.weights) weights.push_back(common_json{{"id", weight.id}, {"name", weight.name}, {"bytes", weight.bytes}});
    for (const auto & node : trace.nodes) {
        auto parents = common_json::array(), uses = common_json::array();
        for (auto id : node.parents) parents.push_back(id);
        for (auto id : node.weights) uses.push_back(id);
        nodes.push_back(common_json{{"id", node.id}, {"name", node.name}, {"op", node.op}, {"parents", parents}, {"weights", uses}});
    }
    const common_json output{{"architecture", architecture}, {"backend", "CPU"},
        {"backend_commit", KOFF_TRACE_BACKEND_COMMIT}, {"n_ctx", 4096}, {"n_batch", 128}, {"n_ubatch", 128},
        {"n_threads", 2}, {"flash_attention", false}, {"type_k", "q8_0"}, {"type_v", "f16"},
        {"weights", weights}, {"nodes", nodes}};
    // Exclusive create also protects standalone CLI callers against a destination appearing
    // between the initial check and completion of the CPU probe.
    const auto json = output.dump(2) + "\n";
    FILE * destination = fopen(argv[3], "wbx");
    require(destination, "refusing existing/unwritable graph trace");
    bool written = fwrite(json.data(), 1, json.size(), destination) == json.size() && fflush(destination) == 0;
    if (fclose(destination) != 0) written = false;
    require(written, "cannot write graph trace");
    std::cerr << "Captured " << nodes.size() << " DAG nodes and " << weights.size() << " weights on CPU\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
}
