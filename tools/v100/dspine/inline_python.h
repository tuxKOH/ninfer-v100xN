#pragma once

#include <Python.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::dspine_experiment {

// The SM70 build and the Torch environment can use different Python minor
// versions. Resolve only stable CPython API entry points from the latter.
class InlinePython {
public:
    explicit InlinePython(const char* artifact) {
        const char* library = std::getenv("NINFER_DSPINE_PYTHON");
        const char* draft = std::getenv("NINFER_DSPINE_DRAFT");
        if (library == nullptr || draft == nullptr) {
            throw std::invalid_argument("DSpine inline mode requires a Python library and draft directory");
        }
        library_ = dlopen(library, RTLD_NOW | RTLD_GLOBAL);
        if (library_ == nullptr) { throw std::runtime_error(dlerror()); }
        initialize_ = load<decltype(initialize_)>("Py_Initialize");
        import_ = load<decltype(import_)>("PyImport_ImportModule");
        call_ = load<decltype(call_)>("PyObject_CallMethod");
        decref_ = load<decltype(decref_)>("Py_DecRef");
        error_ = load<decltype(error_)>("PyErr_Print");
        ensure_ = load<decltype(ensure_)>("PyGILState_Ensure");
        release_ = load<decltype(release_)>("PyGILState_Release");
        save_ = load<decltype(save_)>("PyEval_SaveThread");
        initialize_();
        module_ = import_("worker");
        if (module_ == nullptr) { python_failure("import"); }
        check(call_(module_, "inline_start", "ss", artifact, draft), "loading weights");
        save_();
    }

    InlinePython(const InlinePython&) = delete;
    InlinePython& operator=(const InlinePython&) = delete;

    void append(const void* features, std::int32_t start, std::int32_t count, void* stream) {
        const auto gil = ensure_();
        try {
            check(call_(module_, "inline_append", "KiiK", address(features), start, count,
                        address(stream)), "appending committed features");
        } catch (...) {
            release_(gil);
            throw;
        }
        release_(gil);
    }

    void propose(std::int32_t frontier, std::int32_t anchor, std::int32_t count,
                 std::int32_t width, void* output, void* stream) {
        invoke("inline_propose", "iiiiKK", frontier, anchor, count, width,
               address(output), address(stream));
    }


private:
    template <class... Args>
    void invoke(const char* method, const char* format, Args... arguments) {
        const auto gil = ensure_();
        try {
            check(call_(module_, method, format, arguments...), method);
        } catch (...) {
            release_(gil);
            throw;
        }
        release_(gil);
    }

    static unsigned long long address(const void* pointer) {
        return static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(pointer));
    }

    template <class Function>
    Function load(const char* name) const {
        auto symbol = dlsym(library_, name);
        if (symbol == nullptr) { throw std::runtime_error(std::string("missing Python API ") + name); }
        return reinterpret_cast<Function>(symbol);
    }

    [[noreturn]] void python_failure(const char* phase) const {
        error_();
        throw std::runtime_error(std::string("DSpine inline Python failed at ") + phase);
    }

    void check(PyObject* result, const char* phase) const {
        if (result == nullptr) { python_failure(phase); }
        decref_(result);
    }

    void* library_;
    PyObject* module_;
    decltype(&Py_Initialize) initialize_;
    decltype(&PyImport_ImportModule) import_;
    decltype(&PyObject_CallMethod) call_;
    decltype(&Py_DecRef) decref_;
    decltype(&PyErr_Print) error_;
    decltype(&PyGILState_Ensure) ensure_;
    decltype(&PyGILState_Release) release_;
    decltype(&PyEval_SaveThread) save_;
};

inline InlinePython* inline_drafter = nullptr;

inline void start_inline_drafter(const char* artifact) {
    static InlinePython connection(artifact);
    inline_drafter = &connection;
}

} // namespace ninfer::dspine_experiment
