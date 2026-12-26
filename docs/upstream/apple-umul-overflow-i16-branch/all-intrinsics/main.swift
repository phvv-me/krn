import Foundation
import Metal

// Runs every kernel named in names.txt over the same 8 pairs and prints the whole count buffer of each.
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(URL: URL(fileURLWithPath: "kernel.metallib"))
let a: [UInt16] = [1, 2, 3, 100, 255, 256, 300, 65535]
let b: [UInt16] = [1, 2, 3, 100, 255, 256, 300, 1]
let queue = device.makeCommandQueue()!
print("overflow".padding(toLength: 18, withPad: " ", startingAt: 0), "-", zip(a, b).map { UInt32($0) * UInt32($1) > 65535 ? 1 : 0 })
for name in try String(contentsOfFile: "names.txt", encoding: .utf8).split(separator: "\n").map(String.init) {
    guard let pipeline = try? device.makeComputePipelineState(function: library.makeFunction(name: name)!) else {
        print(name.padding(toLength: 18, withPad: " ", startingAt: 0), "pipeline creation failed")
        continue
    }
    let first = device.makeBuffer(bytes: a, length: 2 * a.count, options: .storageModeShared)!
    let second = device.makeBuffer(bytes: b, length: 2 * a.count, options: .storageModeShared)!
    let count = device.makeBuffer(length: 4 * (a.count + 1), options: .storageModeShared)!
    memset(count.contents(), 0, count.length)
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(first, offset: 0, index: 0)
    encoder.setBuffer(second, offset: 0, index: 1)
    encoder.setBuffer(count, offset: 0, index: 2)
    encoder.dispatchThreads(MTLSize(width: a.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: a.count, height: 1, depth: 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    let stored = count.contents().bindMemory(to: UInt32.self, capacity: a.count + 1)
    print(name.padding(toLength: 18, withPad: " ", startingAt: 0), stored[0], (1...a.count).map { Int(stored[$0]) })
}
