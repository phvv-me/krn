import Foundation
import Metal

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void powers(constant float& x [[buffer(0)]], device const float* y [[buffer(1)]],
                   device float* out [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) { out[i] = precise::pow(x, y[i]); }
"""
let device = MTLCreateSystemDefaultDevice()!
let options = MTLCompileOptions()
options.mathMode = .safe
let library = try device.makeLibrary(source: source, options: options)
let state = try device.makeComputePipelineState(function: library.makeFunction(name: "powers")!)
var x = Float(1).nextDown
let y: [Float] = [-8.4e8, -8.5e8, -1.2e9, 8.5e8, 1.2e9]
let out = device.makeBuffer(length: 4 * y.count)!
let command = device.makeCommandQueue()!.makeCommandBuffer()!
let encoder = command.makeComputeCommandEncoder()!
encoder.setComputePipelineState(state)
encoder.setBytes(&x, length: 4, index: 0)
encoder.setBuffer(device.makeBuffer(bytes: y, length: 4 * y.count)!, offset: 0, index: 1)
encoder.setBuffer(out, offset: 0, index: 2)
encoder.dispatchThreads(MTLSize(width: y.count, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: y.count, height: 1, depth: 1))
encoder.endEncoding()
command.commit()
command.waitUntilCompleted()
print(device.name, ProcessInfo.processInfo.operatingSystemVersionString)
let got = out.contents().bindMemory(to: Float.self, capacity: y.count)
for i in y.indices {
    print("precise::pow(\(x), \(y[i])) = \(got[i]), exact \(Float(pow(Double(x), Double(y[i]))))")
}
