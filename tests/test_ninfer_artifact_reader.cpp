#include "artifact/reader.h"
#include "artifact_fixture.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using ninfer::artifact::NumericFormat;
using ninfer::artifact::ObjectDescriptor;
using ninfer::artifact::Reader;
using ninfer::artifact::ResourceDescriptor;
using ninfer::artifact::StorageLayout;
using ninfer::artifact::TensorDescriptor;
using Json = nlohmann::json;
using ninfer::test::artifact_fixture::write_fixture;

Json normative_directory() {
    return {
        {"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
        {"objects", Json::array({
                        {{"name", "resource"},
                         {"kind", "resource"},
                         {"encoding", "raw-bytes-v1"},
                         {"offset", 0},
                         {"bytes", 3}},
                        {{"name", "bf16"},
                         {"kind", "tensor"},
                         {"shape", {2, 3}},
                         {"format", "BF16"},
                         {"layout", "contiguous-le-v1"},
                         {"offset", 256},
                         {"bytes", 12}},
                        {{"name", "fp32_scalar"},
                         {"kind", "tensor"},
                         {"shape", Json::array()},
                         {"format", "FP32"},
                         {"layout", "contiguous-le-v1"},
                         {"offset", 512},
                         {"bytes", 4}},
                        {{"name", "i32"},
                         {"kind", "tensor"},
                         {"shape", {2}},
                         {"format", "I32"},
                         {"layout", "contiguous-le-v1"},
                         {"offset", 768},
                         {"bytes", 8}},
                        {{"name", "q4"},
                         {"kind", "tensor"},
                         {"shape", {1, 1}},
                         {"format", "Q4G64_F16S"},
                         {"layout", "row-split-k128-v1"},
                         {"offset", 1024},
                         {"bytes", 260}},
                        {{"name", "q5"},
                         {"kind", "tensor"},
                         {"shape", {2, 130}},
                         {"format", "Q5G64_F16S"},
                         {"layout", "row-split-k128-v1"},
                         {"offset", 1536},
                         {"bytes", 528}},
                        {{"name", "q6"},
                         {"kind", "tensor"},
                         {"shape", {1, 64}},
                         {"format", "Q6G64_F16S"},
                         {"layout", "row-split-k128-v1"},
                         {"offset", 2304},
                         {"bytes", 516}},
                        {{"name", "w8"},
                         {"kind", "tensor"},
                         {"shape", {1, 33}},
                         {"format", "W8G32_F16S"},
                         {"layout", "row-split-k128-v1"},
                         {"offset", 3072},
                         {"bytes", 264}},
                        {{"name", "fp8_row"},
                         {"kind", "tensor"},
                         {"shape", {2, 4}},
                         {"format", "FP8_E4M3FN_ROW_BF16S"},
                         {"layout", "row-scale-v1"},
                         {"offset", 3584},
                         {"bytes", 260}},
                        {{"name", "w8_n8k16"},
                         {"kind", "tensor"},
                         {"shape", {8, 128}},
                         {"format", "W8G128_F16S"},
                         {"layout", "volta-w8-n8-k16-v1"},
                         {"offset", 4096},
                         {"bytes", 1040}},
                    })},
    };
}

template <typename Function>
void expect_artifact_error(Function&& function, std::string_view label) {
    try {
        function();
    } catch (const ninfer::artifact::ArtifactError&) { return; }
    throw std::runtime_error(std::string(label) + " was accepted");
}

void test_registered_sizes() {
    using ninfer::artifact::tensor_encoded_size;
    constexpr StorageLayout direct   = StorageLayout::ContiguousLeV1;
    constexpr StorageLayout rows     = StorageLayout::RowSplitK128V1;
    constexpr StorageLayout fp8_rows = StorageLayout::RowScaleV1;

    const std::array<std::uint64_t, 2> shape_2x3 = {2, 3};
    const std::array<std::uint64_t, 1> shape_2   = {2};
    const std::array<std::uint64_t, 2> q4_shape  = {1, 1};
    const std::array<std::uint64_t, 2> q5_shape  = {2, 130};
    const std::array<std::uint64_t, 2> q6_shape  = {1, 64};
    const std::array<std::uint64_t, 2> w8_shape  = {1, 33};
    const std::array<std::uint64_t, 2> fp8_shape = {2, 4};

    if (tensor_encoded_size(direct, NumericFormat::BF16, shape_2x3) != 12 ||
        tensor_encoded_size(direct, NumericFormat::FP32, {}) != 4 ||
        tensor_encoded_size(direct, NumericFormat::I32, shape_2) != 8 ||
        tensor_encoded_size(direct, NumericFormat::I64, shape_2) != 16 ||
        tensor_encoded_size(direct, NumericFormat::U8, shape_2) != 2 ||
        tensor_encoded_size(direct, NumericFormat::FP8_E4M3FN, shape_2) != 2 ||
        tensor_encoded_size(rows, NumericFormat::Q4G64_F16S, q4_shape) != 260 ||
        tensor_encoded_size(rows, NumericFormat::Q5G64_F16S, q5_shape) != 528 ||
        tensor_encoded_size(rows, NumericFormat::Q6G64_F16S, q6_shape) != 516 ||
        tensor_encoded_size(rows, NumericFormat::W8G32_F16S, w8_shape) != 264 ||
        tensor_encoded_size(fp8_rows, NumericFormat::FP8_E4M3FN_ROW_BF16S, fp8_shape) != 260) {
        throw std::runtime_error("registered encoded-size calculation is wrong");
    }
    expect_artifact_error([&] { tensor_encoded_size(fp8_rows, NumericFormat::NVFP4, fp8_shape); },
                          "row-scale format mismatch");
    expect_artifact_error(
        [&] { tensor_encoded_size(fp8_rows, NumericFormat::FP8_E4M3FN_ROW_BF16S, shape_2); },
        "row-scale rank mismatch");
    constexpr auto w8_tiles = StorageLayout::VoltaW8N8K16V1;
    constexpr auto w8_format = NumericFormat::W8G128_F16S;
    const std::array<std::uint64_t, 2> w8_partial_rows{12, 128};
    const std::array<std::uint64_t, 2> w8_partial_columns{8, 144};
    expect_artifact_error([&] { tensor_encoded_size(w8_tiles, w8_format, w8_partial_rows); },
                          "Volta N8/K16 partial N8 tile");
    expect_artifact_error([&] { tensor_encoded_size(w8_tiles, w8_format, w8_partial_columns); },
                          "Volta N8/K16 partial K128 group");
    const std::array<std::uint64_t, 2> valid_tiles{8, 128};
    expect_artifact_error([&] { tensor_encoded_size(w8_tiles, NumericFormat::W8G32_F16S, valid_tiles); },
                          "Volta N8/K16 numeric format mismatch");
}

void test_normative_fixture() {
    auto fixture = write_fixture(normative_directory(), "valid");
    Reader reader(fixture.path);
    if (reader.identity().model_id != "fixture-model" ||
        reader.identity().weights_id != "fixture-weights" || reader.objects().size() != 10 ||
        reader.payload_offset() != 4096) {
        throw std::runtime_error("fixture root descriptor mismatch");
    }

    const std::array<std::string_view, 10> expected_names = {
        "resource", "bf16", "fp32_scalar", "i32", "q4", "q5", "q6", "w8", "fp8_row", "w8_n8k16",
    };
    for (std::size_t i = 0; i < expected_names.size(); ++i) {
        const auto& object = reader.objects()[i];
        if (ninfer::artifact::object_name(object) != expected_names[i] ||
            reader.find(expected_names[i]) != &object) {
            throw std::runtime_error("fixture name index mismatch");
        }
        const auto payload = reader.payload(object);
        if (payload.absolute_offset !=
                reader.payload_offset() + ninfer::artifact::object_offset(object) ||
            payload.data.size() != ninfer::artifact::object_bytes(object) ||
            payload.data.front() != std::byte(i + 1) || payload.data.back() != std::byte(i + 1)) {
            throw std::runtime_error("fixture payload span mismatch");
        }
    }
    if (reader.find("missing") != nullptr) {
        throw std::runtime_error("missing object unexpectedly resolved");
    }

    const auto* resource = std::get_if<ResourceDescriptor>(&reader.objects().front());
    const auto* q5       = std::get_if<TensorDescriptor>(reader.find("q5"));
    const auto* fp8      = std::get_if<TensorDescriptor>(reader.find("fp8_row"));
    const auto* w8       = std::get_if<TensorDescriptor>(reader.find("w8_n8k16"));
    if (resource == nullptr || q5 == nullptr || q5->shape != std::vector<std::uint64_t>({2, 130}) ||
        q5->format != NumericFormat::Q5G64_F16S || q5->layout != StorageLayout::RowSplitK128V1 ||
        fp8 == nullptr || fp8->shape != std::vector<std::uint64_t>({2, 4}) ||
        fp8->format != NumericFormat::FP8_E4M3FN_ROW_BF16S ||
        fp8->layout != StorageLayout::RowScaleV1 ||
        w8 == nullptr || w8->shape != std::vector<std::uint64_t>({8, 128}) ||
        w8->format != NumericFormat::W8G128_F16S || w8->layout != StorageLayout::VoltaW8N8K16V1 ||
        ninfer::artifact::layout_name(w8->layout) != "volta-w8-n8-k16-v1") {
        throw std::runtime_error("fixture object signature mismatch");
    }
}

void test_common_validation() {
    {
        auto directory                   = normative_directory();
        directory["objects"][5]["bytes"] = 527;
        auto fixture                     = write_fixture(directory, "wrong_encoded_size");
        expect_artifact_error([&] { Reader reader(fixture.path); }, "wrong encoded size");
    }
    {
        auto directory                    = normative_directory();
        directory["objects"][1]["offset"] = 257;
        auto fixture                      = write_fixture(directory, "misaligned_offset");
        expect_artifact_error([&] { Reader reader(fixture.path); }, "misaligned offset");
    }
    {
        auto directory = normative_directory();
        auto fixture =
            write_fixture(directory, "legacy_v1", ninfer::test::artifact_fixture::kV1Magic);
        try {
            Reader reader(fixture.path);
        } catch (const ninfer::artifact::ArtifactError& error) {
            if (std::string_view(error.what())
                    .find("python3 -m tools.artifact.migrate_v1_to_v2 <artifact>") ==
                std::string_view::npos) {
                throw std::runtime_error("v1 rejection omitted the migration command");
            }
            return;
        }
        throw std::runtime_error("v1 artifact was accepted");
    }
}

void test_memory_image() {
    auto fixture = write_fixture(normative_directory(), "memory_image");
    Reader original(fixture.path);
    std::uint64_t completed = 0;
    auto image = original.retain_in_memory([&](auto done, auto total) {
        if (done < completed || done > total) { throw std::runtime_error("invalid copy progress"); }
        completed = done;
    });
    if (completed != original.file_bytes()) { throw std::runtime_error("incomplete host image"); }
    std::filesystem::remove(fixture.path);
    Reader resident(image);
    image.reset();
    if (resident.identity().model_id != original.identity().model_id ||
        resident.file_bytes() != original.file_bytes()) {
        throw std::runtime_error("host image metadata mismatch");
    }
    for (const auto& object : original.objects()) {
        const auto a = original.payload(object).data;
        const auto b = resident.payload(ninfer::artifact::object_name(object)).data;
        if (!std::equal(a.begin(), a.end(), b.begin(), b.end())) {
            throw std::runtime_error("host image changed original packed bytes");
        }
    }
    alignas(4096) std::array<std::byte, 16384> buffer{};
    const auto bytes = resident.read_direct(0, buffer);
    auto again = resident.retain_in_memory();
    if (bytes != resident.file_bytes() ||
        !std::equal(buffer.begin(), buffer.begin() + bytes, again->begin())) {
        throw std::runtime_error("host image aligned reads / EOF differ");
    }
}

} // namespace

int main() {
    try {
        test_registered_sizes();
        test_normative_fixture();
        test_common_validation();
        test_memory_image();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
