import Foundation
import Metal

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void by_constant(device const half* x [[buffer(0)]], device half* out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) { out[i] = x[i] / 1.5h; }
kernel void by_precise(device const half* x [[buffer(0)]], device half* out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { out[i] = precise::divide(x[i], 1.5h); }
kernel void by_value(device const half* x [[buffer(0)]], device half* out [[buffer(1)]],
                     constant half& y [[buffer(2)]], uint i [[thread_position_in_grid]]) { out[i] = x[i] / y; }
"""
let device = MTLCreateSystemDefaultDevice()!
let options = MTLCompileOptions()
options.mathMode = .safe
let library = try device.makeLibrary(source: source, options: options)
let queue = device.makeCommandQueue()!
let count = 1 << 16
let given = (0..<count).map { Float16(bitPattern: UInt16($0)) }
let x = device.makeBuffer(bytes: given, length: 2 * count)!
var divisor: Float16 = 1.5
print(device.name, ProcessInfo.processInfo.operatingSystemVersionString)
for name in ["by_constant", "by_precise", "by_value"] {
    let state = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let out = device.makeBuffer(length: 2 * count)!
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(state)
    encoder.setBuffer(x, offset: 0, index: 0)
    encoder.setBuffer(out, offset: 0, index: 1)
    encoder.setBytes(&divisor, length: 2, index: 2)
    encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    let got = out.contents().bindMemory(to: Float16.self, capacity: count)
    let normal = given.indices.filter { given[$0].isFinite && abs(Double(given[$0]) / 1.5) >= 0x1p-14 }
    let wrong = normal.filter { got[$0] != Float16(Double(given[$0]) / 1.5) }
    let first = wrong.first(where: { given[$0] >= 1 }).map {
        "\(given[$0]) / 1.5 = \(got[$0]), exact \(Float16(Double(given[$0]) / 1.5))"
    } ?? ""
    print(name, "wrong", wrong.count, "of", normal.count, first)
}
