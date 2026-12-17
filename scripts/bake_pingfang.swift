import Foundation
import CoreGraphics
import CoreText

// Bake Apple native CoreText PingFangSC-Regular bitmaps into public/assets/pingfang-glyphs.bin
// Format PFG1:
//   Header (16 bytes): "PFG1" | u32 count | u16 bmpSize(24) | u16 canonicalFs(20) | i16 originX*10 | i16 baseY*10
//   Meta (count * 8 bytes): u32 codePoint | f32 advanceRatio
//   Bitmaps (count * 288 bytes): 4-bit packed grayscale (24*24/2 bytes per glyph)

let repoRoot = FileManager.default.currentDirectoryPath
let chineseTsPath = "\(repoRoot)/src/engine/chinese3500.ts"
let outDir = "\(repoRoot)/public/assets"
let outPath = "\(outDir)/pingfang-glyphs.bin"

try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

let tsText = try String(contentsOfFile: chineseTsPath, encoding: .utf8)
var chars: [Character] = []
var seen = Set<Character>()

let asciiAndPunct = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ，。？！：；、,.?!:;-_+/()[]{}@#%&*='\" "
for ch in asciiAndPunct {
    if seen.insert(ch).inserted { chars.append(ch) }
}

var inQuote = false
for ch in tsText {
    if ch == "'" { inQuote.toggle(); continue }
    if inQuote && ch >= "\u{4e00}" && ch <= "\u{9fff}" {
        if seen.insert(ch).inserted { chars.append(ch) }
    }
}

let bmpSize = 24
let canonicalFs: CGFloat = 20.0
let originX: CGFloat = 2.0
let baselineY: CGFloat = 18.5

let font = CTFontCreateWithName("PingFangSC-Regular" as CFString, canonicalFs, nil)
let colorSpace = CGColorSpaceCreateDeviceGray()

var out = Data()
out.append(contentsOf: [UInt8]("PFG1".utf8))

func appendU32(_ v: UInt32) {
    var le = v.littleEndian
    out.append(Data(bytes: &le, count: 4))
}
func appendU16(_ v: UInt16) {
    var le = v.littleEndian
    out.append(Data(bytes: &le, count: 2))
}
func appendI16(_ v: Int16) {
    var le = v.littleEndian
    out.append(Data(bytes: &le, count: 2))
}
func appendF32(_ v: Float32) {
    var bits = v.bitPattern.littleEndian
    out.append(Data(bytes: &bits, count: 4))
}

appendU32(UInt32(chars.count))
appendU16(UInt16(bmpSize))
appendU16(UInt16(canonicalFs))
appendI16(Int16(round(originX * 10)))
appendI16(Int16(round(baselineY * 10)))

var bitmapData = Data(capacity: chars.count * (bmpSize * bmpSize / 2))
var pixels = [UInt8](repeating: 0, count: bmpSize * bmpSize)

for ch in chars {
    let s = String(ch)
    let scalar = s.unicodeScalars.first!.value
    let attr = NSAttributedString(string: s, attributes: [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(gray: 1.0, alpha: 1.0)
    ])
    let line = CTLineCreateWithAttributedString(attr)
    let adv = Float32(CTLineGetTypographicBounds(line, nil, nil, nil) / canonicalFs)

    appendU32(scalar)
    appendF32(adv)

    pixels.withUnsafeMutableBytes { buf in
        memset(buf.baseAddress!, 0, bmpSize * bmpSize)
        if let ctx = CGContext(
            data: buf.baseAddress,
            width: bmpSize,
            height: bmpSize,
            bitsPerComponent: 8,
            bytesPerRow: bmpSize,
            space: colorSpace,
            bitmapInfo: 0
        ) {
            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)
            ctx.textPosition = CGPoint(x: originX, y: CGFloat(bmpSize) - baselineY)
            CTLineDraw(line, ctx)
        }
    }

    // Flip top-down and pack 2 pixels (4-bit each) per byte
    var packed = [UInt8](repeating: 0, count: bmpSize * bmpSize / 2)
    var pi = 0
    for y in 0..<bmpSize {
        let srcRow = (bmpSize - 1 - y) * bmpSize
        var x = 0
        while x < bmpSize {
            let p0 = UInt8(min(15, (Int(pixels[srcRow + x]) * 15 + 127) / 255))
            let p1 = UInt8(min(15, (Int(pixels[srcRow + x + 1]) * 15 + 127) / 255))
            packed[pi] = (p0 << 4) | p1
            pi += 1
            x += 2
        }
    }
    bitmapData.append(contentsOf: packed)
}

out.append(bitmapData)
try out.write(to: URL(fileURLWithPath: outPath))
print("Baked \(chars.count) Apple PingFangSC-Regular glyphs -> \(outPath) (\(out.count) bytes)")
