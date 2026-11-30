import AVFoundation
import CoreImage
import Foundation
import Vision
import simd

typealias Joint = VNHumanBodyPoseObservation.JointName
let jointNames: [(String, Joint)] = [
    ("nose", .nose), ("eyeL", .leftEye), ("eyeR", .rightEye),
    ("earL", .leftEar), ("earR", .rightEar), ("neck", .neck), ("hips", .root),
    ("shoulderL", .leftShoulder), ("elbowL", .leftElbow), ("wristL", .leftWrist),
    ("shoulderR", .rightShoulder), ("elbowR", .rightElbow), ("wristR", .rightWrist),
    ("hipL", .leftHip), ("kneeL", .leftKnee), ("ankleL", .leftAnkle),
    ("hipR", .rightHip), ("kneeR", .rightKnee), ("ankleR", .rightAnkle)
]

@available(macOS 14.0, *)
func depthCandidate(_ handler: VNImageRequestHandler) -> [String: [Double]]? {
    let request = VNDetectHumanBodyPose3DRequest()
    guard (try? handler.perform([request])) != nil, let body = request.results?.first else { return nil }
    let jointNames3D: [(String, VNHumanBodyPose3DObservation.JointName)] = [
        ("head", .centerHead), ("neck", .centerShoulder), ("hips", .root),
        ("shoulderL", .leftShoulder), ("elbowL", .leftElbow), ("wristL", .leftWrist),
        ("shoulderR", .rightShoulder), ("elbowR", .rightElbow), ("wristR", .rightWrist),
        ("hipL", .leftHip), ("kneeL", .leftKnee), ("ankleL", .leftAnkle),
        ("hipR", .rightHip), ("kneeR", .rightKnee), ("ankleR", .rightAnkle)
    ]
    var result = [String: [Double]]()
    let cameraInverse = simd_inverse(body.cameraOriginMatrix)
    for (key, name) in jointNames3D {
        guard let modelPoint = try? body.recognizedPoint(name),
              let imagePoint = try? body.pointInImage(name) else { continue }
        let p = cameraInverse * modelPoint.position
        let v = p.columns.3
        let row = [imagePoint.x, 1 - imagePoint.y, Double(v.x), Double(v.y), Double(v.z)]
        if row.allSatisfy(\.isFinite) { result[key] = row }
    }
    return result.isEmpty ? nil : result
}

struct Region: Decodable {
    let start: Int
    let end: Int
    let keys: [[Double]]
    let rotate: Bool?
}

struct Detection: Encodable {
    var method: String
    var points: [String: [Double]]
}

struct Frame: Encodable {
    let frame: Int
    let seconds: Double
    let poses: [Detection]
    let depth: [String: [Double]]?
}

func rounded(_ value: Double, _ scale: Double = 10000) -> Double {
    (value * scale).rounded() / scale
}

func rectangle(_ keys: [[Double]], frame: Int, width: Int, height: Int) -> CGRect? {
    guard let first = keys.first, first.count == 5 else { return nil }
    var values = first
    if Double(frame) >= keys.last![0] { values = keys.last! }
    else if Double(frame) > first[0] {
        for i in 1..<keys.count where Double(frame) <= keys[i][0] {
            let a = keys[i-1], b = keys[i]
            let u = (Double(frame) - a[0]) / (b[0] - a[0])
            values = a.enumerated().map { $0.element + u * (b[$0.offset] - $0.element) }
            break
        }
    }
    let left = (values[1] - values[3] / 2) * Double(width)
    let bottom = (1 - values[2] - values[4] / 2) * Double(height)
    return CGRect(x: left, y: bottom, width: values[3] * Double(width), height: values[4] * Double(height))
        .integral.intersection(CGRect(x: 0, y: 0, width: width, height: height))
}

func detect(_ handler: VNImageRequestHandler, method: String, map: (Double, Double) -> (Double, Double)) -> [Detection] {
    let request = VNDetectHumanBodyPoseRequest()
    guard (try? handler.perform([request])) != nil, let observations = request.results else { return [] }
    return observations.compactMap { person in
        guard let points = try? person.recognizedPoints(.all) else { return nil }
        var result = [String: [Double]]()
        for (name, joint) in jointNames {
            guard let landmark = points[joint], landmark.confidence >= 0.08 else { continue }
            let (x, y) = map(landmark.location.x, landmark.location.y)
            let row = [rounded(x), rounded(y), rounded(Double(landmark.confidence))]
            if row.allSatisfy(\.isFinite) { result[name] = row }
        }
        return result.count >= 3 ? Detection(method: method, points: result) : nil
    }
}

func run() async throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard args.count >= 2 else {
        FileHandle.standardError.write(Data("Usage: detect-pose VIDEO OUTPUT.json [REGIONS.json|-] [DEPTH_STEP] [FRAME_LIMIT]\n".utf8))
        exit(2)
    }
    let url = URL(fileURLWithPath: args[0])
    let out = URL(fileURLWithPath: args[1])
    let regions: [Region] = args.count > 2 && args[2] != "-"
        ? try JSONDecoder().decode([Region].self, from: Data(contentsOf: URL(fileURLWithPath: args[2]))) : []
    let depthStep = args.count > 3 ? (Int(args[3]) ?? 0) : 0
    let limit = args.count > 4 ? (Int(args[4]) ?? Int.max) : Int.max
    let asset = AVURLAsset(url: url)
    guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw CocoaError(.fileReadCorruptFile) }
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ])
    output.alwaysCopiesSampleData = false
    reader.add(output)
    guard reader.startReading() else { throw reader.error ?? CocoaError(.fileReadCorruptFile) }
    let ci = CIContext(options: [.cacheIntermediates: false])
    var frames: [Frame] = []
    while frames.count < limit, let sample = output.copyNextSampleBuffer() {
        try autoreleasepool {
            let n = frames.count
            let seconds = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
            guard let buffer = CMSampleBufferGetImageBuffer(sample), seconds.isFinite else { throw CocoaError(.fileReadCorruptFile) }
            let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
            let full = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up, options: [:])
            var poses = detect(full, method: "full") { x, y in (x, 1 - y) }
            for region in regions where region.start <= n && n < region.end {
                if
                let rect = rectangle(region.keys, frame: n, width: w, height: h), rect.width >= 20, rect.height >= 20 {
                let cropped = CIImage(cvPixelBuffer: buffer).cropped(to: rect)
                    .applyingFilter("CIGammaAdjust", parameters: ["inputPower": 0.76])
                if let pixels = ci.createCGImage(cropped, from: rect) {
                    let orientations: [CGImagePropertyOrientation] = region.rotate == true ? [.up, .left, .right, .down] : [.up]
                    for orientation in orientations {
                        let handler = VNImageRequestHandler(cgImage: pixels, orientation: orientation, options: [:])
                        poses.append(contentsOf: detect(handler, method: orientation == .up ? "crop" : "crop-rotated") { x, y in
                            let point: (Double, Double)
                            switch orientation {
                            case .left: point = (y, 1 - x)
                            case .right: point = (1 - y, x)
                            case .down: point = (1 - x, 1 - y)
                            default: point = (x, y)
                            }
                            let (px, py) = point
                            return ((rect.minX + px * rect.width) / Double(w), 1 - (rect.minY + py * rect.height) / Double(h))
                        })
                    }
                }
            }
            }
            var depth: [String: [Double]]?
            if #available(macOS 14.0, *), depthStep > 0, n % depthStep == 0, !poses.isEmpty {
                depth = depthCandidate(VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up, options: [:]))
            }
            frames.append(Frame(frame: n, seconds: seconds, poses: poses, depth: depth))
            if n % 90 == 89 {
                FileHandle.standardError.write(Data(("Analyzed " + String(n + 1) + " frames\n").utf8))
            }
        }
    }
    if reader.status == .failed { throw reader.error ?? CocoaError(.fileReadCorruptFile) }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(frames).write(to: out, options: .atomic)
}
do {
    try await run()
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
