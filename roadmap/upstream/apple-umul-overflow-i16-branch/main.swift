import Foundation
import Metal

// Runs the 3 kernels of kernel.metallib over the same 8 pairs of 16-bit unsigned operands. Each kernel writes 1
// where the product a[i] * b[i] overflows 16 bits: 2 of the 8 do, 256 * 256 and 300 * 300.
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(URL: URL(fileURLWithPath: "kernel.metallib"))
let a: [UInt16] = [1, 2, 3, 100, 255, 256, 300, 65535]
let b: [UInt16] = [1, 2, 3, 100, 255, 256, 300, 1]
let queue = device.makeCommandQueue()!
print(device.name, "/", ProcessInfo.processInfo.operatingSystemVersionString)
print("a       ", a)
print("b       ", b)
print("expected", zip(a, b).map { UInt32($0) * UInt32($1) > 65535 ? 1 : 0 })
for name in ["branch16", "value16", "branch32"] {
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let first = device.makeBuffer(bytes: a, length: 2 * a.count, options: .storageModeShared)!
    let second = device.makeBuffer(bytes: b, length: 2 * a.count, options: .storageModeShared)!
    let flag = device.makeBuffer(length: 4 * a.count, options: .storageModeShared)!
    memset(flag.contents(), 0, flag.length)
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(first, offset: 0, index: 0)
    encoder.setBuffer(second, offset: 0, index: 1)
    encoder.setBuffer(flag, offset: 0, index: 2)
    encoder.dispatchThreads(MTLSize(width: a.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: a.count, height: 1, depth: 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    let stored = flag.contents().bindMemory(to: UInt32.self, capacity: a.count)
    print(name, (0..<a.count).map { Int(stored[$0]) })
}
