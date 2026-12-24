// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "openvino/util/common_util.hpp"
#include "common_test_utils/node_builders/eltwise.hpp"
#include "common_test_utils/node_builders/fake_quantize.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/subtract.hpp"

namespace ov {
namespace test {
typedef std::tuple<Shape,                                              // Input shape
                   element::Type,                                      // Input precision
                   std::pair<std::vector<float>, std::vector<float>>,  // ScaleShift scales and shifts
                   std::vector<std::vector<float>>,                    // Quantize intervals
                   std::string                                         // Device name
                   >
    FuseScaleShiftAndQuantizeTuple;

class FuseScaleShiftAndFakeQuantizeTest : public testing::WithParamInterface<FuseScaleShiftAndQuantizeTuple>,
                                          virtual public SubgraphBaseStaticTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FuseScaleShiftAndQuantizeTuple>& obj) {
        const auto& [inputShape, inputPrecision, scaleShift, quantizeIntervals, targetName] = obj.param;
        std::ostringstream results;

        results << "IS=" << inputShape << "_InPRC=" << inputPrecision
                << "_Scale=" << ov::util::vector_to_string(scaleShift.first)
                << "_Shift=" << ov::util::vector_to_string(scaleShift.second) << "_Intervals=";
        for (const auto& vecInt : quantizeIntervals) {
            results << ov::util::vector_to_string(vecInt) << ",";
        }

        results << "targetDevice=" << targetName;

        return results.str();
    }

protected:
    void SetUp() override {
        const auto& [inputShape, inputPrecision, scaleShift, quantizeIntervals, _targetDevice] = this->GetParam();
        targetDevice = _targetDevice;
        const auto param = std::make_shared<ov::op::v0::Parameter>(inputPrecision, inputShape);
        Shape constShape = Shape(inputShape.size(), 1);
        constShape[1] = scaleShift.second.size();
        const auto subtract = std::make_shared<ov::op::v1::Subtract>(
            param,
            std::make_shared<ov::op::v0::Constant>(inputPrecision, constShape, scaleShift.second));
        const auto multiply = std::make_shared<ov::op::v1::Multiply>(
            param,
            std::make_shared<ov::op::v0::Constant>(inputPrecision, constShape, scaleShift.first));
        Shape inConstShape = Shape(inputShape.size(), 1);
        inConstShape[1] = quantizeIntervals[0].size();
        const auto quantize = ov::test::utils::make_fake_quantize(multiply,
                                                                inputPrecision,
                                                                256,
                                                                inConstShape,
                                                                quantizeIntervals[0],
                                                                quantizeIntervals[1],
                                                                quantizeIntervals[2],
                                                                quantizeIntervals[3]);
        ov::ResultVector results{std::make_shared<ov::op::v0::Result>(quantize)};
        function = std::make_shared<ov::Model>(results, ov::ParameterVector{param}, "FuseScaleShiftAndQuantize");
        if (inputPrecision == element::f32) {
            abs_threshold = 2e-7;
        }
    }
};

TEST_P(FuseScaleShiftAndFakeQuantizeTest, CompareWithRefs) {
    run();
}

namespace {
std::vector<Shape> inputShapes{{1, 4, 16, 16},
                               {8, 4, 16, 16},
                               {1, 4, 16, 16, 16},
                               {8, 4, 16, 16, 16},
                               {1, 4, 16, 16, 16, 16},
                               {8, 4, 16, 16, 16, 16}};

std::vector<std::pair<std::vector<float>, std::vector<float>>> scaleShifts{
    {{30.f}, {17.f}},       // actually fused in LPT
    {{-30.f}, {0.f}},       // fused with crop bound invert
    {{-17.f}, {12.f}},      // fused with crop bound invert
    {{-1.23e-44f}, {0.f}},  // fused with denormal handling
    {{0.f}, {0.f}},         // not fused
    {{0.f}, {18.f}},        // not fused
};

std::vector<std::vector<std::vector<float>>> quantizes{
    {{-1.f}, {5.f}, {-5.f}, {1.f}},
    {{2.f}, {4.f}, {-4.f}, {-2.f}},
    {{-1.28f}, {1.27f}, {-1.28f}, {1.27f}},
    {{0.f}, {2.55f}, {0.f}, {2.55f}},
};

INSTANTIATE_TEST_SUITE_P(smoke_FuseScaleShiftAndFakeQuantize,
                         FuseScaleShiftAndFakeQuantizeTest,
                         ::testing::Combine(::testing::ValuesIn(inputShapes),
                                            ::testing::Values(element::f32),
                                            ::testing::ValuesIn(scaleShifts),
                                            ::testing::ValuesIn(quantizes),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         FuseScaleShiftAndFakeQuantizeTest::getTestCaseName);
}  // namespace

/*
 * The channel axis of MatMul is the last one, the channel axis of FakeQuantize is another one. The scale shift between
 * them can be fused into FakeQuantize only if FakeQuantize becomes a post operation of MatMul.
 *
 *          Param   Const (weights)
 *             \     /
 *             MatMul
 *             /    \     Const (one value per index of the last axis)
 *            /      \     /
 *       Result     ScaleShift
 *     (optional)       |
 *                 FakeQuantize (per tensor or over axis 1)
 *                      |
 *                    Result
 */
typedef std::tuple<InputShape,           // Data shape
                   size_t,               // Size of the last axis after MatMul
                   utils::EltwiseTypes,  // Scale shift operation
                   bool,                 // MatMul has one more consumer
                   bool                  // FakeQuantize has one range per index of axis 1
                   >
    FuseScaleShiftAndQuantizeAfterMatMulTuple;

class FuseScaleShiftAndFakeQuantizeAfterMatMulTest
    : public testing::WithParamInterface<FuseScaleShiftAndQuantizeAfterMatMulTuple>,
      virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FuseScaleShiftAndQuantizeAfterMatMulTuple>& obj) {
        const auto& [dataShape, outputSize, scaleShiftType, secondConsumer, perChannelQuantize] = obj.param;
        std::ostringstream results;
        results << "IS=" << dataShape << "_OC=" << outputSize << "_ScaleShift=" << scaleShiftType
                << "_SecondConsumer=" << secondConsumer << "_PerChannelQuantize=" << perChannelQuantize;
        return results.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [dataShape, outputSize, scaleShiftType, secondConsumer, perChannelQuantize] = this->GetParam();
        init_input_shapes({dataShape});
        const auto param = std::make_shared<ov::op::v0::Parameter>(element::f32, inputDynamicShapes.front());
        const auto rank = inputDynamicShapes.front().size();
        const auto inputSize = targetStaticShapes.front().front().back();
        const auto channels = targetStaticShapes.front().front()[1];

        const auto weights = std::make_shared<ov::op::v0::Constant>(
            utils::create_and_fill_tensor(element::f32, Shape{inputSize, outputSize}, utils::InputGenerateData(-1, 3)));
        const auto matMul = std::make_shared<ov::op::v0::MatMul>(param, weights);

        Shape scaleShiftShape(rank, 1);
        scaleShiftShape.back() = outputSize;
        std::vector<float> scaleShiftValues(outputSize);
        for (size_t i = 0; i < outputSize; i++) {
            scaleShiftValues[i] = static_cast<float>(i + 1);
        }
        const auto scaleShiftConst =
            std::make_shared<ov::op::v0::Constant>(element::f32, scaleShiftShape, scaleShiftValues);
        const auto scaleShift = utils::make_eltwise(matMul, scaleShiftConst, scaleShiftType);

        // The distance between two quantization levels is 1 and all values are integers, so nothing depends on rounding
        Shape intervalShape(rank, 1);
        intervalShape[1] = perChannelQuantize ? channels : 1;
        std::vector<float> low(intervalShape[1]);
        std::vector<float> high(intervalShape[1]);
        for (size_t i = 0; i < low.size(); i++) {
            low[i] = -50.f - 10.f * i;
            high[i] = low[i] + 255.f;
        }
        const auto quantize =
            utils::make_fake_quantize(scaleShift, element::f32, 256, intervalShape, low, high, low, high);

        OutputVector results{quantize};
        if (secondConsumer) {
            results.push_back(matMul);
        }
        function = std::make_shared<ov::Model>(results, ov::ParameterVector{param}, "FuseScaleShiftAfterMatMul");
        // The results are integers, but where 0 is right the reference implementation can return about 1e-6
        abs_threshold = 1e-4;
    }

    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& param = function->get_parameters().front();
        inputs.insert({param,
                       utils::create_and_fill_tensor(param->get_element_type(),
                                                     targetInputStaticShapes.front(),
                                                     utils::InputGenerateData(-5, 10))});
    }
};

TEST_P(FuseScaleShiftAndFakeQuantizeAfterMatMulTest, CompareWithRefs) {
    run();
}

namespace {
const std::vector<InputShape> matMulDataShapes{
    {{}, {{2, 4, 16}}},
    {{-1, -1, 16}, {{2, 4, 16}, {1, 4, 16}}},
    {{}, {{2, 4, 5, 16}}},
    {{-1, -1, -1, 16}, {{2, 4, 5, 16}, {1, 4, 3, 16}}},
    {{-1, -1, -1, -1, 16}, {{2, 4, 3, 5, 16}, {1, 4, 5, 3, 16}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_FuseScaleShiftAndFakeQuantizeAfterMatMul,
                         FuseScaleShiftAndFakeQuantizeAfterMatMulTest,
                         ::testing::Combine(::testing::ValuesIn(matMulDataShapes),
                                            ::testing::Values(4, 7),  // 4 is also the size of axis 1
                                            ::testing::Values(utils::EltwiseTypes::ADD, utils::EltwiseTypes::MULTIPLY),
                                            ::testing::Bool(),
                                            ::testing::Bool()),
                         FuseScaleShiftAndFakeQuantizeAfterMatMulTest::getTestCaseName);
}  // namespace
}  // namespace test
}  // namespace ov
