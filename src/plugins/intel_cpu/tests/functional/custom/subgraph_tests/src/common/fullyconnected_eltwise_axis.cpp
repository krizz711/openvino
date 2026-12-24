// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <functional>
#include <numeric>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/subtract.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {

/*
 * MatMul with constant weights is executed as FullyConnected. Its post operations are applied either per tensor or over
 * the last axis, so an operation with one value per index of another axis must not be fused.
 *
 *     Param   Const (weights)
 *        \     /
 *        MatMul   Const (one value per index of the axis)
 *            \     /
 *           Operation
 *               |
 *             Result
 */
using NamedOperation =
    std::pair<std::string, std::function<std::shared_ptr<Node>(const Output<Node>&, const Output<Node>&)>>;

using FullyConnectedEltwiseAxisParams = std::tuple<InputShape,       // data shape
                                                   size_t,           // size of the last output axis
                                                   bool,             // values over the last axis or over axis 1
                                                   NamedOperation>;  // operation after MatMul

class FullyConnectedEltwiseAxisCPUTest : public testing::WithParamInterface<FullyConnectedEltwiseAxisParams>,
                                         virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<FullyConnectedEltwiseAxisParams>& obj) {
        const auto& [dataShape, outputSize, overLastAxis, operation] = obj.param;
        std::ostringstream result;
        result << "IS=" << dataShape << "_";
        result << "OC=" << outputSize << "_";
        result << "axis=" << (overLastAxis ? "last" : "1") << "_";
        result << "op=" << operation.first;
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [dataShape, outputSize, overLastAxis, operation] = GetParam();
        init_input_shapes({dataShape});

        const auto param = std::make_shared<op::v0::Parameter>(element::f32, inputDynamicShapes.front());
        const auto inputSize = static_cast<size_t>(param->get_partial_shape().rbegin()->get_length());
        // positive and negative values, so that PRelu has something to do
        const utils::InputGenerateData weightsRange(-5, 10);
        const auto weights = std::make_shared<op::v0::Constant>(
            utils::create_and_fill_tensor(element::f32, Shape{inputSize, outputSize}, weightsRange));
        const auto matMul = std::make_shared<op::v0::MatMul>(param, weights);

        const auto& outputShape = matMul->get_output_partial_shape(0);
        const size_t axis = overLastAxis ? outputShape.size() - 1 : 1;
        Shape valuesShape(outputShape.size(), 1);
        valuesShape[axis] = outputShape[axis].get_length();
        // all values are different and not zero
        std::vector<float> values(valuesShape[axis]);
        std::iota(values.begin(), values.end(), 1.0F);
        const auto valuesConst = op::v0::Constant::create(element::f32, valuesShape, values);

        const auto result = operation.second(matMul, valuesConst);
        function = std::make_shared<Model>(OutputVector{result}, ParameterVector{param}, "FullyConnectedEltwiseAxis");
    }
};

TEST_P(FullyConnectedEltwiseAxisCPUTest, CompareWithRefs) {
    run();
#if defined(OPENVINO_ARCH_X86_64)
    // The values over the last axis must still be fused. 5D data is not checked: there Snippets can take the operation
    const bool overLastAxis = std::get<2>(GetParam());
    if (overLastAxis && inputDynamicShapes.front().size() == 4) {
        CheckNumberOfNodesWithTypes(compiledModel, {"Eltwise", "Subgraph"}, 0);
    }
#endif
}

namespace {

const std::vector<InputShape> dataShapes = {
    {{}, {{2, 4, 8, 16}}},
    {{-1, 4, 8, 16}, {{2, 4, 8, 16}, {1, 4, 8, 16}}},
    {{-1, 4, -1, 16}, {{2, 4, 8, 16}, {1, 4, 3, 16}}},
    {{-1, 4, -1, -1, 16}, {{2, 4, 3, 8, 16}, {1, 4, 5, 3, 16}}},
};

// 4 is also the size of axis 1
const std::vector<size_t> outputSizes = {4, 5};

template <typename T>
NamedOperation operation() {
    return {T::get_type_info_static().name, [](const Output<Node>& data, const Output<Node>& values) {
                return std::make_shared<T>(data, values);
            }};
}

const std::vector<NamedOperation> operations = {
    operation<op::v1::Add>(),
    operation<op::v1::Subtract>(),
    operation<op::v1::Multiply>(),
    operation<op::v1::Divide>(),
    operation<op::v0::PRelu>(),
};

INSTANTIATE_TEST_SUITE_P(smoke_FC_EltwiseAxis,
                         FullyConnectedEltwiseAxisCPUTest,
                         ::testing::Combine(::testing::ValuesIn(dataShapes),
                                            ::testing::ValuesIn(outputSizes),
                                            ::testing::Bool(),
                                            ::testing::ValuesIn(operations)),
                         FullyConnectedEltwiseAxisCPUTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
