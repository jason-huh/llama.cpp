#include "llama.h"
#include "common.h"

#include <cstdio>
#include <string>
#include <vector>

static llama_model * load_vocab(const char * path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load vocab '%s'\n", path);
    }
    return model;
}

static bool contains_token(const std::vector<llama_token> & tokens, llama_token id) {
    for (llama_token tok : tokens) {
        if (tok == id) {
            return true;
        }
    }
    return false;
}

static llama_token find_token(const llama_vocab * vocab, const char * text) {
    const int n = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < n; i++) {
        const char * piece = llama_vocab_get_text(vocab, i);
        if (piece != nullptr && std::string(piece) == text) {
            return i;
        }
    }
    return LLAMA_TOKEN_NULL;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <gemma-or-chat-vocab> <mpt-vocab>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model * model_chat = load_vocab(argv[1]);
    llama_model * model_mpt  = load_vocab(argv[2]);
    if (model_chat == nullptr || model_mpt == nullptr) {
        return 1;
    }

    const llama_vocab * vocab_chat = llama_model_get_vocab(model_chat);
    const llama_vocab * vocab_mpt  = llama_model_get_vocab(model_mpt);

    const llama_token channel_id = find_token(vocab_chat, "<|channel>");
    if (channel_id == LLAMA_TOKEN_NULL) {
        fprintf(stderr, "missing USER_DEFINED token <|channel>\n");
        return 1;
    }
    if ((llama_vocab_get_attr(vocab_chat, channel_id) & LLAMA_TOKEN_ATTR_USER_DEFINED) == 0) {
        fprintf(stderr, "<|channel> is not USER_DEFINED\n");
        return 1;
    }

    const std::string chat_text = "hello <|channel>world";
    const auto parsed = common_tokenize(vocab_chat, chat_text, false, false, true);
    const auto plain  = common_tokenize(vocab_chat, chat_text, false, false, false);
    if (!contains_token(parsed, channel_id)) {
        fprintf(stderr, "default parse_special=false should still emit USER_DEFINED <|channel>\n");
        return 1;
    }
    if (contains_token(plain, channel_id)) {
        fprintf(stderr, "parse_user_defined=false still emitted USER_DEFINED <|channel>\n");
        return 1;
    }

    const llama_token space_id = find_token(vocab_mpt, "                        ");
    if (space_id == LLAMA_TOKEN_NULL) {
        fprintf(stderr, "missing whitespace USER_DEFINED token\n");
        return 1;
    }
    const auto spaced = common_tokenize(vocab_mpt, "                        x", false, false, false);
    if (spaced.empty() || spaced.front() != space_id) {
        fprintf(stderr, "whitespace USER_DEFINED token was not preserved\n");
        return 1;
    }

    llama_model_free(model_chat);
    llama_model_free(model_mpt);
    llama_backend_free();
    printf("OK\n");
    return 0;
}
