#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${FORKMIND_VERSION:-2.0.0}"
DIST="$ROOT/dist"
APP="$DIST/ForkMind.app"
DMG_STAGE="$DIST/dmg_stage"
DMG_PATH="$DIST/ForkMind-${VERSION}-arm64.dmg"

echo "[1/5] Preparing ForkMind.app bundle layout..."
rm -rf "$APP" "$DMG_STAGE" "$DMG_PATH"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/forkmind"

echo "[2/5] Compiling native Swift menubar binary (arm64)..."
swiftc -O -target arm64-apple-macosx14.0 \
  -framework Cocoa -framework WebKit \
  "$ROOT/macos/ForkMindMenuBar.swift" \
  -o "$APP/Contents/MacOS/ForkMind"

echo "[3/5] Generating Info.plist and AppIcon.icns..."
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>ja</string>
    <key>CFBundleExecutable</key>
    <string>ForkMind</string>
    <key>CFBundleIdentifier</key>
    <string>com.forkmind.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>ForkMind</string>
    <key>CFBundleDisplayName</key>
    <string>ForkMind</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
EOF

# Generate a crisp minimalist macOS icon (1024x1024 PNG -> .icns) using pure Python zlib + sips + iconutil
ICONSET="$DIST/AppIcon.iconset"
rm -rf "$ICONSET"
mkdir -p "$ICONSET"
python3 - "$ICONSET/icon_512x512@2x.png" <<'PY'
import math, struct, sys, zlib
W = H = 1024
rows = bytearray()
for y in range(H):
    rows.append(0)
    ny = (y - H / 2) / (H / 2)
    for x in range(W):
        nx = (x - W / 2) / (W / 2)
        # Rounded squircle mask
        d = (abs(nx) ** 4.5 + abs(ny) ** 4.5) ** (1 / 4.5)
        if d > 0.92:
            rows.extend((0, 0, 0, 0))
            continue
        # Deep indigo-to-cyan tech gradient
        t = (nx + ny + 2.0) / 4.0
        r = int(14 + 28 * t)
        g = int(24 + 85 * t)
        b = int(48 + 150 * t)
        # Forked glowing Y-branch glyph in center
        glow = 0.0
        # Stem: x near 0, y in [0.05, 0.55]
        if 0.02 <= ny <= 0.56:
            glow = max(glow, math.exp(-((nx / 0.095) ** 2)))
        # Left fork: (-0.34, -0.42) to (0, 0.05)
        if -0.46 <= ny <= 0.06:
            tx = -0.34 * (0.05 - ny) / 0.47
            glow = max(glow, math.exp(-(((nx - tx) / 0.095) ** 2)))
            tx2 = 0.34 * (0.05 - ny) / 0.47
            glow = max(glow, math.exp(-(((nx - tx2) / 0.095) ** 2)))
        # Three luminous nodes
        for cx, cy in ((0.0, 0.54), (-0.34, -0.42), (0.34, -0.42)):
            dist2 = (nx - cx) ** 2 + (ny - cy) ** 2
            glow = max(glow, math.exp(-dist2 / 0.014))
        if glow > 0.38:
            mix = min(1.0, (glow - 0.38) / 0.55)
            r = int(r * (1 - mix) + 120 * mix)
            g = int(g * (1 - mix) + 215 * mix)
            b = int(b * (1 - mix) + 255 * mix)
        rows.extend((min(255, r), min(255, g), min(255, b), 255))

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

ihdr = struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
PY

for sz in 16 32 128 256 512; do
  sips -z "$sz" "$sz" "$ICONSET/icon_512x512@2x.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
  sz2=$((sz * 2))
  if [ "$sz2" -le 512 ]; then
    sips -z "$sz2" "$sz2" "$ICONSET/icon_512x512@2x.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
  fi
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET"

echo "[4/5] Bundling ForkMind Python server & modules..."
PY_FILES=(
  server.py backend_proxy.py chat_ui.py settings_ui.py dashboard.py
  web_tools.py easy_mem.py harness_zero.py ja_guard.py
  ontology_sqlite.py brain_vault.py memory_sleep.py memory_safety.py
  skill_store.py sleep_controller.py compat_api.py embeddings.py
  profiles.py structured.py vision.py pend_verifier.py dflash_mlx.py
  qwen4_forkmind.py batcher.py council.py engine.py engram.py
  gradient_memory.py harness.py rescue.py shared_prefix.py udr.py
)
for f in "${PY_FILES[@]}"; do
  if [ -f "$ROOT/$f" ]; then
    cp "$ROOT/$f" "$APP/Contents/Resources/forkmind/"
  fi
done
if [ -d "$ROOT/omlx_kernels" ]; then
  cp -R "$ROOT/omlx_kernels" "$APP/Contents/Resources/forkmind/"
  find "$APP/Contents/Resources/forkmind/omlx_kernels" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
fi

# Ad-hoc codesign for clean execution on Apple Silicon
codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || true

echo "[5/5] Creating compressed macOS Disk Image (.dmg)..."
mkdir -p "$DMG_STAGE"
cp -R "$APP" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"
hdiutil create \
  -volname "ForkMind ${VERSION}" \
  -srcfolder "$DMG_STAGE" \
  -ov -format UDZO \
  "$DMG_PATH" >/dev/null
rm -rf "$DMG_STAGE"

ls -lh "$DMG_PATH"
echo "BUILD_OK: $DMG_PATH"
