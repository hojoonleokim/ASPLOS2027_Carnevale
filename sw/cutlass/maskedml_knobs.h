// Options of the kernels
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

#define MASKEDML_KNOB_SLOTS 384
#define MASKEDML_KNOB_NAME_MAX 64
#define MASKEDML_KNOB_VALUE_MAX 128

extern "C" {
void maskedml_knob_set(const char* name, const char* value);
const char* maskedml_knob(const char* name);

unsigned maskedml_knob_version(void);

}

// Value of an option, read once
struct MaskedmlKnobInt {
    const char* name;
    int fallback;
    int value;
    unsigned version;
    int get() {
        const unsigned v = maskedml_knob_version();
        if (version != v + 1u) {
            const char* e = maskedml_knob(name);
            value = e ? std::atoi(e) : fallback;
            version = v + 1u;
        }
        return value;
    }
};
#define MASKEDML_KNOB_INT(var, knob_name, dflt) \
    static MaskedmlKnobInt var{knob_name, (dflt), 0, 0u}

struct MaskedmlKnobStr {
    const char* name;
    const char* value;
    unsigned version;
    const char* get() {
        const unsigned v = maskedml_knob_version();
        if (version != v + 1u) {
            value = maskedml_knob(name);
            version = v + 1u;
        }
        return value;
    }
};
#define MASKEDML_KNOB_STR(var, knob_name) \
    static MaskedmlKnobStr var{knob_name, nullptr, 0u}
#define MASKEDML_KNOB_STR_GET(var, knob_name) \
    ([]() -> const char* { MASKEDML_KNOB_STR(var, knob_name); return var.get(); }())
