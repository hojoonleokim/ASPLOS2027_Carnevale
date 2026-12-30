#include <pybind11/pybind11.h>

#include <string>

#include "maskedml_knobs.h"

namespace py = pybind11;

PYBIND11_MODULE(maskedml_knobs, m) {
    m.doc() = "Options of the kernels";
    m.def("set", [](const std::string& name, const std::string& value) {
        if (name.size() >= MASKEDML_KNOB_NAME_MAX)
            throw std::runtime_error("knob name too long for the native table: " + name);
        if (value.size() >= MASKEDML_KNOB_VALUE_MAX)
            throw std::runtime_error("knob value too long for the native table: " + name);
        maskedml_knob_set(name.c_str(), value.c_str());
    }, py::arg("name"), py::arg("value"));
}
