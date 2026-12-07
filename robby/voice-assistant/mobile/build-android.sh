#!/usr/bin/env bash
# Build the universal Android package using only the official SDK and JDK.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sdk=${ANDROID_HOME:-"$HOME/.cache/robby-android"}
export JAVA_HOME=${JAVA_HOME:-"$sdk/jdk"} PATH="$sdk/platform-tools:$PATH"
bt="$sdk/build-tools/35.0.0"
jar="$sdk/platforms/android-35/android.jar"
origin=${ROBBY_ORIGIN:-https://ourselves-edgar-outlets-pump.trycloudflare.com}
[[ "$origin" =~ ^https://[a-zA-Z0-9.-]+(:[0-9]+)?$ ]] || { echo "ROBBY_ORIGIN must be an HTTPS origin" >&2; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{classes,dex,assets/static/mobile}
static="$here/../static"
for file in local-gaze.js gaze.js companion.js companion.css wake-echo.js roboteur-capture.js avatar-petting.js client.js clock.js desk-robot3d.js emotions.js avatar-actions.js emotion-catalog.json rig.js software-surface.js; do cp "$static/$file" "$stage/assets/static/"; done
# The APK must also work without fetching identity models or executable JS over the network.
mkdir -p "$stage/assets/static/speaker-models" "$stage/assets/static/vendor/onnxruntime"
python3 "$here/../prepare_browser_buddy.py" --runtime-only
python3 "$here/prepare-speaker-models.py"
for file in local-speaker.js speaker-worker.js speaker-fbank.js; do cp "$static/$file" "$stage/assets/static/"; done
cp "$static/speaker-models/"{silero_vad.onnx,wespeaker_uint8.onnx,NOTICE.txt} "$stage/assets/static/speaker-models/"
cp "$static/vendor/onnxruntime/"{ort.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm,LICENSE} "$stage/assets/static/vendor/onnxruntime/"
python3 "$here/prepare-gaze.py"
mkdir -p "$stage/assets/static/deps/wasm"
cp "$static/deps/"{mediapipe-vision-0.10.21.js,face_landmarker.task,mediapipe-LICENSE.txt} "$stage/assets/static/deps/"
cp "$static/deps/wasm/"vision_wasm_nosimd_internal.{js,wasm} "$stage/assets/static/deps/wasm/"
cp "$static/mobile/"* "$stage/assets/static/mobile/"
printf 'package org.laion.robby; final class BuildHost {static final String ORIGIN="%s";}\n' "$origin" > "$stage/BuildHost.java"
"$JAVA_HOME/bin/javac" --release 8 -classpath "$jar" -d "$stage/classes" "$stage/BuildHost.java" "$here/android/src/org/laion/robby/Room.java"
"$JAVA_HOME/bin/jar" cf "$stage/app.jar" -C "$stage/classes" .
"$bt/d8" --min-api 26 --lib "$jar" --output "$stage/dex" "$stage/app.jar"
"$bt/aapt2" compile --dir "$here/android/res" -o "$stage/res.zip"
"$bt/aapt2" link -I "$jar" --manifest "$here/android/AndroidManifest.xml" -A "$stage/assets" -R "$stage/res.zip" -o "$stage/base.apk"
(cd "$stage/dex"; zip -q "$stage/base.apk" classes.dex)
"$bt/zipalign" -f -p 4 "$stage/base.apk" "$stage/aligned.apk"
signing=${ROBBY_SIGNING_DIR:-"$HOME/.config/robby-mobile-signing"}
(umask 077; mkdir -p "$signing"
 if [[ ! -e "$signing/release.p12" ]]; then
   openssl rand -hex 32 > "$signing/password"
   "$JAVA_HOME/bin/keytool" -genkeypair -storetype PKCS12 -keystore "$signing/release.p12" -storepass:file "$signing/password" -alias robby -keyalg RSA -keysize 3072 -validity 10000 -dname "CN=Robby Mobile"
 fi)
out=${1:-"$here/build/Robby.apk"}
mkdir -p "$(dirname "$out")"
"$bt/apksigner" sign --ks "$signing/release.p12" --ks-pass "file:$signing/password" --out "$out" "$stage/aligned.apk"
"$bt/apksigner" verify --verbose "$out"
sha256sum "$out"
