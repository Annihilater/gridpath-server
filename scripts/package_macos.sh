#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <tag> <rust_target> <artifact_name>" >&2
  exit 1
fi

TAG="$1"
TARGET="$2"
ARTIFACT_NAME="$3"
SHORT_VER="${TAG#v}"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${ROOT_DIR}/target/${TARGET}/release"
ICON_PNG="${ROOT_DIR}/assets/icon_1024.png"

for bin in gridpath-server gridpath-headless gridpath-diff; do
  if [ ! -f "${BIN_DIR}/${bin}" ]; then
    echo "Missing binary: ${BIN_DIR}/${bin}" >&2
    exit 1
  fi
done

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gridpath-pkg.XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

APP_NAME="GridPath Server.app"
APP_DIR="${STAGE_DIR}/dmg/${APP_NAME}"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources" "${STAGE_DIR}/dmg/cli"

# Copy GUI executable into .app bundle
cp "${BIN_DIR}/gridpath-server" "${APP_DIR}/Contents/MacOS/gridpath-server"
chmod +x "${APP_DIR}/Contents/MacOS/gridpath-server"

# Copy headless & diff CLI tools into cli/ beside the .app
cp "${BIN_DIR}/gridpath-headless" "${STAGE_DIR}/dmg/cli/gridpath-headless"
cp "${BIN_DIR}/gridpath-diff" "${STAGE_DIR}/dmg/cli/gridpath-diff"
cp "${ROOT_DIR}/README.md" "${STAGE_DIR}/dmg/cli/README.md"
chmod +x "${STAGE_DIR}/dmg/cli/gridpath-headless" "${STAGE_DIR}/dmg/cli/gridpath-diff"

# Generate native macOS .icns from 1024x1024 PNG
if [ -f "${ICON_PNG}" ]; then
  ICONSET="${STAGE_DIR}/AppIcon.iconset"
  mkdir -p "${ICONSET}"
  for sz in 16 32 128 256 512; do
    sips -z "${sz}" "${sz}" "${ICON_PNG}" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    sips -z "${sz2}" "${sz2}" "${ICON_PNG}" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
  done
  iconutil -c icns "${ICONSET}" -o "${APP_DIR}/Contents/Resources/AppIcon.icns"
fi

# Write Info.plist
cat > "${APP_DIR}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>zh_CN</string>
  <key>CFBundleDisplayName</key>
  <string>GridPath Server</string>
  <key>CFBundleExecutable</key>
  <string>gridpath-server</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>com.annihilater.gridpath-server</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>GridPath Server</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${SHORT_VER}</string>
  <key>CFBundleVersion</key>
  <string>${SHORT_VER}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

# Ad-hoc code sign the bundle (required on Apple Silicon macOS)
codesign --force --deep --sign - "${APP_DIR}"
codesign --verify --deep --strict "${APP_DIR}"

# Add Applications drag-and-drop shortcut
ln -s /Applications "${STAGE_DIR}/dmg/Applications"

mkdir -p "${ROOT_DIR}/dist"
DMG_OUT="${ROOT_DIR}/dist/gridpath-server-${TAG}-${ARTIFACT_NAME}.dmg"
rm -f "${DMG_OUT}"

hdiutil create \
  -volname "GridPath Server ${TAG}" \
  -srcfolder "${STAGE_DIR}/dmg" \
  -ov \
  -format UDZO \
  "${DMG_OUT}" >/dev/null

echo "Created ${DMG_OUT}"
