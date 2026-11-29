"""Build the standalone eager DSpine experiment with the current NInfer libraries."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sysconfig

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ROOT / "tools/v100/dspine"
FAMILY = Path("targets/qwen3_6/impl/runtime")
TARGET = Path("targets/qwen3_6_27b/impl")


def overlay(shadow, path, substitutions):
    source = (ROOT / "src" / path).read_text()
    for before, after in substitutions:
        if source.count(before) != 1:
            raise RuntimeError(f"{path}: expected a single occurrence of {before!r}")
        source = source.replace(before, after)
    output = shadow / path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)


def make_overlay(shadow):
    overlay(shadow, FAMILY / "layouts_impl.h", [
        ('#include "targets/qwen3_6/impl/runtime/instance.h"',
         '#include "targets/qwen3_6/impl/runtime/instance.h"\n#include "experiment.h"'),
        ('    case SpeculativeBackend::DFlash:\n        if (kMaximumDFlashDraftTokens == 0) {',
         '    case SpeculativeBackend::DFlash: {\n        if (kMaximumDFlashDraftTokens == 0) {'),
        ('        break;\n    }\n    if (options.tp != 1 && options.tp != 2 && options.tp != 4) {',
         '        break;\n    }\n    }\n    if (options.tp != 1 && options.tp != 2 && options.tp != 4) {'),
        ('        if (options.speculative.draft_tokens == 0 ||\n'
         '            options.speculative.draft_tokens > kMaximumDFlashDraftTokens) {',
         '''        const bool dspine = dspine_experiment::enabled();
        if (dspine && (options.max_concurrency != 1 || (options.tp != 2 && options.tp != 4) || options.use_cuda_graph)) {
            throw std::invalid_argument("DSpine experiment requires eager TP2 or TP4 with one request");
        }
        const auto maximum_drafts = dspine ? kDFlashDecodeMaximumDrafts : kMaximumDFlashDraftTokens;
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > maximum_drafts) {'''),
        ('std::to_string(kMaximumDFlashDraftTokens) + "]");',
         'std::to_string(maximum_drafts) + "]");'),
    ])
    overlay(shadow, FAMILY / "dflash_impl.h", [
        ('#include <cuda_runtime.h>', '#include <cuda_runtime.h>\n\n#include "experiment.h"'),
        ('namespace {\n', '''namespace {

template <class Config>
std::span<const int> target_feature_layers() {
    return dspine_experiment::enabled()
        ? std::span<const int>(dspine_experiment::target_layers)
        : std::span<const int>(Config::target_feature_layers);
}
'''),
        ('.layers          = std::span<const int>(Config::target_feature_layers),',
         '.layers          = target_feature_layers<Config>(),'),
        ('.layers              = std::span<const int>(Config::target_feature_layers),',
         '.layers              = target_feature_layers<Config>(),'),
        ('    return !state.greedy_target && state.execution.peers.size() == 3;',
         '    return !dspine_experiment::enabled() && !state.greedy_target &&'
         ' state.execution.peers.size() == 3;'),
        ('''        append_context_impl<Variant>(state, compact_features, append_positions, append_counts,
                                     lanes, dflash_rows, envelopes.append);

        propose_batch_impl<Variant>(state, frame, batch_size, k, envelopes);''',
         '''        if (dspine_experiment::enabled()) {
            const auto start = state.host_ingress.context_frontiers[0];
            const auto frontier = state.host_ingress.execution_frontiers[0];
            auto stream = state.execution.device.stream;
            auto& drafter = dspine_experiment::worker();
            drafter.append(compact_features, 0, start, frontier - start, stream);
            drafter.propose(frontier, state.host_ingress.anchors[0],
                            state.host_ingress.proposal_extents[0], k, drafts, stream);
            Tensor ids = frame.proposal_ids.slice(1, 0, batch_size);
            ops::prepare_masked_block(anchors, frontiers, valid_columns,
                                      Variant::DFlashConfig::mask_token, ids,
                                      target_positions, stream);
        } else {
            append_context_impl<Variant>(state, compact_features, append_positions, append_counts,
                                         lanes, dflash_rows, envelopes.append);
            propose_batch_impl<Variant>(state, frame, batch_size, k, envelopes);
        }'''),
    ])
    overlay(shadow, FAMILY / "program_impl.h", [
        ('            if (append_size != 0) {',
         '            if (append_size != 0 && !dspine_experiment::enabled()) {'),
    ])
    overlay(shadow, FAMILY / "text_prefill_impl.h", [
        ('#include <cuda_runtime.h>', '#include <cuda_runtime.h>\n\n#include "experiment.h"'),
        ('''            auto& frame  = *state.execution.io.dflash_decode;''',
         '''            if (dspine_experiment::enabled()) {
                dspine_experiment::append_prefill(features, positions, state.execution.device.stream);
                return;
            }
            auto& frame  = *state.execution.io.dflash_decode;'''),
    ])
    overlay(shadow, TARGET / "load/bindings.cpp", [
        ('#include "artifact/typed_binding.h"', '#include "artifact/typed_binding.h"\n\n#include "experiment.h"'),
        ('features.dflash() ? artifact::TensorPlacement::PrimaryDevice',
         'features.dflash() && !dspine_experiment::enabled() ? artifact::TensorPlacement::PrimaryDevice'),
        ('        auto& draft = runtime.dflash.emplace();',
         '        auto& draft = runtime.dflash.emplace();\n'
         '        if (dspine_experiment::enabled()) { return; }'),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="The built SM70 CMake build directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    build, output = args.build.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    commands = [shlex.split(line) for line in subprocess.check_output(
        ["ninja", "-t", "commands", "ninfer-serve"], cwd=build, text=True).splitlines()]
    objects = []
    python_include = "-I" + sysconfig.get_path("include")

    def compile_source(suffix, source, name, include=()):
        original = next(command for command in commands if command[-1].endswith(suffix))
        command = original.copy()
        command[1:1] = include
        result = str(output / (name + ".o"))
        command[command.index("-o") + 1] = result
        command[command.index("-MF") + 1] = str(output / (name + ".d"))
        command[-1] = str(source)
        objects.append(result)
        return subprocess.Popen(command, cwd=build)

    children = [compile_source("/serve/main.cpp", SOURCES / "bench.cpp", "bench",
                               ["-I" + str(ROOT / "third_party"), python_include])]
    if not args.controls_only:
        shadow = output / "shadow"
        make_overlay(shadow)
        includes = ["-I" + str(shadow), "-I" + str(SOURCES), python_include]
        children.append(compile_source(str(TARGET / "variant.cpp"), ROOT / "src" / TARGET / "variant.cpp",
                                       "variant", includes))
        children.append(compile_source(str(TARGET / "load/bindings.cpp"), shadow / TARGET / "load/bindings.cpp",
                                       "bindings", includes))
    statuses = [child.wait() for child in children]
    if any(statuses):
        raise SystemExit(f"DSpine compile failed: {statuses}")
    link = commands[-1][2:-2]
    link[link.index("-o") + 1] = str(output / ("dspine-controls" if args.controls_only else "dspine-live"))
    main_object = next(i for i, item in enumerate(link) if item.endswith("/serve/main.cpp.o"))
    link[main_object:main_object + 1] = objects
    subprocess.run(link, cwd=build, check=True)


if __name__ == "__main__":
    main()
