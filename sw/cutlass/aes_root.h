// Key of the mask generator (host)
#pragma once
#include <string>
#include <torch/extension.h>
#include "aes_keysched.h"

void maskedml_aes_set_root(const unsigned int* rk);

inline void maskedml_aes_set_root_hex(const std::string& hex) {
    TORCH_CHECK(hex.size() == 32, "the AES root must be 32 hex chars (128 bits)");
    unsigned char key[16];
    for (int i = 0; i < 16; ++i) {
        auto nib = [&](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            TORCH_CHECK(false, "the AES root must be hex");
            return 0;
        };
        key[i] = (unsigned char)((nib(hex[2*i]) << 4) | nib(hex[2*i+1]));
    }
    unsigned int rk[44];
    maskedml_aes::aes128_expand_key(key, rk);
    maskedml_aes_set_root(rk);
}

#define MASKEDML_AES_ROOT_PYBIND(m)                                          \
    (m).def("_set_rng_root", &maskedml_aes_set_root_hex,                     \
            "install the 128-bit AES root (32 hex chars)")
