// Key of the mask generator, one copy per translation unit (device)
#pragma once
#include <cstdint>
#include "aes_ctr.cuh"
#include "aes_keysched.h"

void maskedml_aes_set_root(const unsigned int* rk);

#define MASKEDML_AES_ROOT_INSTALL(rk)                                        \
    do {                                                                     \
        cudaMemcpyToSymbol(maskedml_aes::AES_ROOT_RK, (rk),                  \
                           44 * sizeof(unsigned int));                       \
    } while (0)

#define MASKEDML_AES_ROOT_DEFINE                                             \
    void maskedml_aes_set_root(const unsigned int* rk) {                     \
        MASKEDML_AES_ROOT_INSTALL(rk);                                       \
    }
