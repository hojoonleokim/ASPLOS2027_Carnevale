// Options of the kernels
#include "maskedml_knobs.h"

namespace {
struct Slot {
    char name[MASKEDML_KNOB_NAME_MAX];
    char value[MASKEDML_KNOB_VALUE_MAX];
};

Slot g_slots[MASKEDML_KNOB_SLOTS] = {};
unsigned g_version = 0;

}  // namespace

extern "C" {
void maskedml_knob_set(const char* name, const char* value) {
    if (name == nullptr || value == nullptr) return;
    if (std::strlen(name) >= MASKEDML_KNOB_NAME_MAX) return;
    if (std::strlen(value) >= MASKEDML_KNOB_VALUE_MAX) return;
    for (int i = 0; i < MASKEDML_KNOB_SLOTS; ++i) {
        const bool empty = g_slots[i].name[0] == '\0';
        if (!empty && std::strcmp(g_slots[i].name, name) != 0) continue;
        if (!empty && std::strcmp(g_slots[i].value, value) == 0) return;
        std::strcpy(g_slots[i].name, name);
        std::strcpy(g_slots[i].value, value);
        ++g_version;
        return;
    }
}

const char* maskedml_knob(const char* name) {
    if (name == nullptr) return nullptr;
    for (int i = 0; i < MASKEDML_KNOB_SLOTS; ++i) {
        if (g_slots[i].name[0] == '\0') continue;
        if (std::strcmp(g_slots[i].name, name) == 0) return g_slots[i].value;
    }
    return nullptr;
}

unsigned maskedml_knob_version(void) { return g_version; }

}
