// NINFER_ARTIFACT_PROFILE_OVERRIDE: declared identity -> weights profile override.
// Pure registry test: no artifact or GPU required.
#include "artifact/reader.h"
#include "targets/qwen3_6_27b/package.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using ninfer::artifact::ArtifactIdentity;
using Profile = ninfer::targets::qwen3_6_27b::Package::WeightsProfile;

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

void set_override(const char* value) {
    if (value == nullptr) { unsetenv("NINFER_ARTIFACT_PROFILE_OVERRIDE"); }
    else { setenv("NINFER_ARTIFACT_PROFILE_OVERRIDE", value, 1); }
}

const ArtifactIdentity& ressl_like() {
    // Declared identity of a third-party QUASAR-recipe NVFP4 container (v2 framing,
    // no container-ID slot): the operator maps it without touching the artifact.
    static const ArtifactIdentity identity{"qwen3.8-27b", "nvfp4"};
    return identity;
}
} // namespace

int main() {
    try {
        set_override(nullptr);
        require(ninfer::targets::qwen3_6_27b::Package::resolve_weights(ressl_like()) ==
                    Profile::Qwen38Nvfp4,
                "no override keeps the declared profile");

        set_override("qwen3.8-27b/nvfp4=quasar-nvfp4");
        require(ninfer::targets::qwen3_6_27b::Package::resolve_weights(ressl_like()) ==
                    Profile::Qwen38QuasarNvfp4,
                "matching entry maps to the target profile");

        set_override("other-model/nvfp4=quasar-nvfp4,qwen3.8-27b/nvfp4=quasar-nvfp4");
        require(ninfer::targets::qwen3_6_27b::Package::resolve_weights(ressl_like()) ==
                    Profile::Qwen38QuasarNvfp4,
                "second list entry matches");

        set_override("qwen3.8-27b/nvfp4=not-a-profile");
        bool threw = false;
        try {
            ninfer::targets::qwen3_6_27b::Package::resolve_weights(ressl_like());
        } catch (const std::runtime_error&) { threw = true; }
        require(threw, "unknown target profile fails loudly");

        set_override("");
        require(ninfer::targets::qwen3_6_27b::Package::resolve_weights(ressl_like()) ==
                    Profile::Qwen38Nvfp4,
                "empty override is ignored");

        set_override(nullptr);
        std::cout << "OK NINFER_ARTIFACT_PROFILE_OVERRIDE identity mapping, list matching, "
                     "fail-closed unknown profile, empty ignored\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
