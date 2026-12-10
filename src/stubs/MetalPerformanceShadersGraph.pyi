"""The part of PyObjC's MetalPerformanceShadersGraph that `krn.lang.apple.mpsgraph` calls."""

from collections.abc import Mapping, Sequence

import Metal
import MetalPerformanceShaders

MPSGraphPaddingStyleExplicit: int
MPSGraphTensorNamedDataLayoutNCHW: int
MPSGraphTensorNamedDataLayoutOIHW: int
MPSGraphTensorNamedDataLayoutNCDHW: int
MPSGraphTensorNamedDataLayoutOIDHW: int

class MPSGraphTensor: ...
class MPSGraphOperation: ...
class MPSGraphExecutionDescriptor: ...

class MPSGraphTensorData:
    @classmethod
    def alloc(cls) -> MPSGraphTensorData: ...
    def initWithMTLBuffer_shape_dataType_(
        self, buffer: Metal.MTLBuffer, shape: Sequence[int], data_type: int
    ) -> MPSGraphTensorData: ...

class MPSGraphShapedType:
    @classmethod
    def alloc(cls) -> MPSGraphShapedType: ...
    def initWithShape_dataType_(self, shape: Sequence[int], data_type: int) -> MPSGraphShapedType: ...

class MPSGraphDevice:
    @classmethod
    def deviceWithMTLDevice_(cls, device: Metal.MTLDevice) -> MPSGraphDevice: ...

class MPSGraphExecutable:
    def feedTensors(self) -> Sequence[MPSGraphTensor]: ...
    def targetTensors(self) -> Sequence[MPSGraphTensor]: ...
    def encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor_(
        self,
        command: MetalPerformanceShaders.MPSCommandBuffer,
        inputs: Sequence[MPSGraphTensorData],
        results: Sequence[MPSGraphTensorData],
        descriptor: MPSGraphExecutionDescriptor | None,
    ) -> Sequence[MPSGraphTensorData]: ...

class MPSGraphConvolution2DOpDescriptor:
    @classmethod
    def descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout_(
        cls,
        stride_x: int,
        stride_y: int,
        dilation_x: int,
        dilation_y: int,
        groups: int,
        left: int,
        right: int,
        top: int,
        bottom: int,
        style: int,
        data_layout: int,
        weights_layout: int,
    ) -> MPSGraphConvolution2DOpDescriptor: ...

class MPSGraphConvolution3DOpDescriptor:
    @classmethod
    def descriptorWithStrideInX_strideInY_strideInZ_dilationRateInX_dilationRateInY_dilationRateInZ_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingFront_paddingBack_paddingStyle_dataLayout_weightsLayout_(
        cls,
        stride_x: int,
        stride_y: int,
        stride_z: int,
        dilation_x: int,
        dilation_y: int,
        dilation_z: int,
        groups: int,
        left: int,
        right: int,
        top: int,
        bottom: int,
        front: int,
        back: int,
        style: int,
        data_layout: int,
        weights_layout: int,
    ) -> MPSGraphConvolution3DOpDescriptor: ...

class MPSGraph:
    @classmethod
    def new(cls) -> MPSGraph: ...
    def placeholderWithShape_dataType_name_(
        self, shape: Sequence[int], data_type: int, name: str | None
    ) -> MPSGraphTensor: ...
    def convolution2DWithSourceTensor_weightsTensor_descriptor_name_(
        self,
        source: MPSGraphTensor,
        weights: MPSGraphTensor,
        descriptor: MPSGraphConvolution2DOpDescriptor,
        name: str | None,
    ) -> MPSGraphTensor: ...
    def convolutionTranspose2DWithSourceTensor_weightsTensor_outputShape_descriptor_name_(
        self,
        source: MPSGraphTensor,
        weights: MPSGraphTensor,
        shape: Sequence[int],
        descriptor: MPSGraphConvolution2DOpDescriptor,
        name: str | None,
    ) -> MPSGraphTensor: ...
    def convolution3DWithSourceTensor_weightsTensor_descriptor_name_(
        self,
        source: MPSGraphTensor,
        weights: MPSGraphTensor,
        descriptor: MPSGraphConvolution3DOpDescriptor,
        name: str | None,
    ) -> MPSGraphTensor: ...
    def convolution3DDataGradientWithIncomingGradientTensor_weightsTensor_outputShape_forwardConvolutionDescriptor_name_(
        self,
        gradient: MPSGraphTensor,
        weights: MPSGraphTensor,
        shape: Sequence[int],
        descriptor: MPSGraphConvolution3DOpDescriptor,
        name: str | None,
    ) -> MPSGraphTensor: ...
    def constantWithScalar_dataType_(self, scalar: float, data_type: int) -> MPSGraphTensor: ...
    def additionWithPrimaryTensor_secondaryTensor_name_(
        self, primary: MPSGraphTensor, secondary: MPSGraphTensor, name: str | None
    ) -> MPSGraphTensor: ...
    def subtractionWithPrimaryTensor_secondaryTensor_name_(
        self, primary: MPSGraphTensor, secondary: MPSGraphTensor, name: str | None
    ) -> MPSGraphTensor: ...
    def multiplicationWithPrimaryTensor_secondaryTensor_name_(
        self, primary: MPSGraphTensor, secondary: MPSGraphTensor, name: str | None
    ) -> MPSGraphTensor: ...
    def reLUWithTensor_name_(self, tensor: MPSGraphTensor, name: str | None) -> MPSGraphTensor: ...
    def sigmoidWithTensor_name_(self, tensor: MPSGraphTensor, name: str | None) -> MPSGraphTensor: ...
    def tanhWithTensor_name_(self, tensor: MPSGraphTensor, name: str | None) -> MPSGraphTensor: ...
    def exponentWithTensor_name_(self, tensor: MPSGraphTensor, name: str | None) -> MPSGraphTensor: ...
    def negativeWithTensor_name_(self, tensor: MPSGraphTensor, name: str | None) -> MPSGraphTensor: ...
    def erfWithTensor_name_(self, tensor: MPSGraphTensor, name: str | None) -> MPSGraphTensor: ...
    def softMaxWithTensor_axis_name_(self, tensor: MPSGraphTensor, axis: int, name: str | None) -> MPSGraphTensor: ...
    def sliceTensor_dimension_start_length_name_(
        self, tensor: MPSGraphTensor, dimension: int, start: int, length: int, name: str | None
    ) -> MPSGraphTensor: ...
    def reshapeTensor_withShape_name_(
        self, tensor: MPSGraphTensor, shape: Sequence[int], name: str | None
    ) -> MPSGraphTensor: ...
    def transposeTensor_permutation_name_(
        self, tensor: MPSGraphTensor, permutation: Sequence[int], name: str | None
    ) -> MPSGraphTensor: ...
    def matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        self, primary: MPSGraphTensor, secondary: MPSGraphTensor, name: str | None
    ) -> MPSGraphTensor: ...
    def compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor_(
        self,
        device: MPSGraphDevice,
        feeds: Mapping[MPSGraphTensor, MPSGraphShapedType],
        targets: Sequence[MPSGraphTensor],
        operations: Sequence[MPSGraphOperation] | None,
        descriptor: None,
    ) -> MPSGraphExecutable: ...
    def castTensor_toType_name_(self, tensor: MPSGraphTensor, data_type: int, name: str | None) -> MPSGraphTensor: ...
    def reductionSumWithTensor_axis_name_(
        self, tensor: MPSGraphTensor, axis: int, name: str | None
    ) -> MPSGraphTensor: ...
    def meanOfTensor_axes_name_(
        self, tensor: MPSGraphTensor, axes: Sequence[int], name: str | None
    ) -> MPSGraphTensor: ...
    def reductionMaximumPropagateNaNWithTensor_axis_name_(
        self, tensor: MPSGraphTensor, axis: int, name: str | None
    ) -> MPSGraphTensor: ...
    def reductionMinimumPropagateNaNWithTensor_axis_name_(
        self, tensor: MPSGraphTensor, axis: int, name: str | None
    ) -> MPSGraphTensor: ...
    def cumulativeSumWithTensor_axis_exclusive_reverse_name_(
        self, tensor: MPSGraphTensor, axis: int, exclusive: bool, reverse: bool, name: str | None
    ) -> MPSGraphTensor: ...
    def cumulativeProductWithTensor_axis_exclusive_reverse_name_(
        self, tensor: MPSGraphTensor, axis: int, exclusive: bool, reverse: bool, name: str | None
    ) -> MPSGraphTensor: ...
    def encodeToCommandBuffer_feeds_targetOperations_resultsDictionary_executionDescriptor_(
        self,
        command: MetalPerformanceShaders.MPSCommandBuffer,
        feeds: Mapping[MPSGraphTensor, MPSGraphTensorData],
        operations: Sequence[MPSGraphOperation] | None,
        results: Mapping[MPSGraphTensor, MPSGraphTensorData],
        descriptor: MPSGraphExecutionDescriptor | None,
    ) -> None: ...
