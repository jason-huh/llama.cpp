#include "llama.h"

#include <cstdio>
#include <cstring>

static llama_model * load_vocab(const char * path, llama_model_kv_override * overrides) {
    llama_model_params params = llama_model_default_params();
    params.vocab_only         = true;
    params.kv_overrides       = overrides;
    return llama_model_load_from_file(path, params);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab-file>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model * model = load_vocab(argv[1], nullptr);
    if (model == nullptr) {
        fprintf(stderr, "%s: failed to load vocab without overrides\n", __func__);
        return 1;
    }
    llama_model_free(model);

    llama_model_kv_override scalar[2] = {};
    scalar[0].tag                     = LLAMA_KV_OVERRIDE_TYPE_BOOL;
    snprintf(scalar[0].key, sizeof(scalar[0].key), "%s", "tokenizer.ggml.add_bos_token");
    scalar[0].val_bool = false;

    model = load_vocab(argv[1], scalar);
    if (model == nullptr) {
        fprintf(stderr, "%s: scalar override was rejected\n", __func__);
        return 1;
    }
    if (llama_vocab_get_add_bos(llama_model_get_vocab(model))) {
        fprintf(stderr, "%s: scalar override did not apply\n", __func__);
        llama_model_free(model);
        return 1;
    }
    llama_model_free(model);

    llama_model_kv_override array_tokens[2] = {};
    array_tokens[0].tag                     = LLAMA_KV_OVERRIDE_TYPE_STR;
    snprintf(array_tokens[0].key, sizeof(array_tokens[0].key), "%s", "tokenizer.ggml.tokens");
    snprintf(array_tokens[0].val_str, sizeof(array_tokens[0].val_str), "%s", "ignored");

    model = load_vocab(argv[1], array_tokens);
    if (model != nullptr) {
        fprintf(stderr, "%s: array override of tokenizer.ggml.tokens was ignored\n", __func__);
        llama_model_free(model);
        return 1;
    }

    llama_model_kv_override array_scores[2] = {};
    array_scores[0].tag                     = LLAMA_KV_OVERRIDE_TYPE_INT;
    snprintf(array_scores[0].key, sizeof(array_scores[0].key), "%s", "tokenizer.ggml.scores");
    array_scores[0].val_i64 = 1;

    model = load_vocab(argv[1], array_scores);
    if (model != nullptr) {
        fprintf(stderr, "%s: array override of tokenizer.ggml.scores was ignored\n", __func__);
        llama_model_free(model);
        return 1;
    }

    llama_backend_free();
    return 0;
}
