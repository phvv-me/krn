import Foundation
import Metal

setvbuf(stdout, nil, _IONBF, 0)
let device = MTLCreateSystemDefaultDevice()!
print(device.name, "/", ProcessInfo.processInfo.operatingSystemVersionString)
let library = try device.makeLibrary(URL: URL(fileURLWithPath: "kernel.metallib"))
print("functions", library.functionNames.sorted())
for name in ["uadd8_branch", "uadd8_value", "umul8_branch"] {
    do {
        _ = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        print(name, "pipeline ok")
    } catch {
        let nsError = error as NSError
        print(name, "pipeline failed:", nsError.localizedDescription)
    }
}
