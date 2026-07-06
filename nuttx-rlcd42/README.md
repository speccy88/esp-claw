# Waveshare ESP32-S3 RLCD 4.2 NuttX ML Bring-Up

This package backs up only the custom logic from the RLCD bring-up. It does not vendor NuttX, NuttX apps, Espressif TFLM, or ESP-NN sources. The scripts clone the official upstream repositories, pin them to known commits, and apply the local board/app patches.

## What It Builds

- NuttX board profile: `esp32s3-rlcd42:mlfb`
- LCD/framebuffer/LVGL support for the Waveshare ESP32-S3 RLCD 4.2 panel
- ES7210 microphone capture through `/dev/audio/pcm_in0`
- `rlcdlvgl`: simple LVGL/framebuffer display proof, without LVGL demos
- `tflmproof`: Espressif `esp-tflite-micro` hello-world inference proof using ESP-NN int8 kernels
- `micword`: always-listening micro speech demo that prints `YES`, `NO`, `UNKNOWN`, or `SILENCE` on serial and the RLCD

The defconfig intentionally leaves `CONFIG_LV_BUILD_EXAMPLES` and `CONFIG_LV_USE_DEMO_WIDGETS` disabled.

## Upstream Pins

The bootstrap script uses the true Apache upstream repositories:

- `https://github.com/apache/nuttx.git` at `a923e4a714d55a4963c0bd68d90a1bb936d200f8`
- `https://github.com/apache/nuttx-apps.git` at `4c560ef0a202aa00657e67f4572aee0ed071bd0f`

The TFLM app build downloads Espressif sources at these pinned commits:

- `https://github.com/espressif/esp-tflite-micro` at `6dcc4ae70959f409bea6795f1cece5a273b4a7a4`
- `https://github.com/espressif/esp-nn` at `b859e50b9019a873f2c271ad51a005d18d1336aa`

## Rebuild From A Fresh Clone

```sh
git clone https://github.com/speccy88/esp-claw.git
cd esp-claw
git checkout codex/nuttx-rlcd42-backup

NUTTXSPACE=.nuttxspace ./nuttx-rlcd42/scripts/bootstrap.sh
NUTTXSPACE=.nuttxspace ./nuttx-rlcd42/scripts/build.sh
NUTTXSPACE=.nuttxspace ./nuttx-rlcd42/scripts/flash.sh /dev/cu.usbmodem101
```

The build script expects `kconfig-frontends` and the ESP32-S3 `xtensa-esp-elf` toolchain on `PATH`. It also looks in the paths used during bring-up:

- `$HOME/.local/nuttx-tools/kconfig-frontends/bin`
- `$HOME/.espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin`

## Runtime Checks

Open the NuttX serial console, then run:

```sh
nsh> tflmproof
nsh> rlcdlvgl 60
nsh> micword 600
```

For noisier serial diagnostics:

```sh
nsh> micword 120 debug
```

`micword` idles during low room noise, captures automatically when the level rises, runs the bundled micro speech model, then rate-limits the decision output so it does not spam `YES`/`NO` several times per second.

## Package Layout

- `manifest.env`: pinned upstream URLs and commits
- `patches/nuttx.patch`: RLCD board files, board Kconfig wiring, and ES7210 gain change
- `patches/apps.patch`: LVGL optional-source filtering, TFLM app integration, Espressif ESP-NN source list, and app Kconfig
- `overlays/apps`: new untracked app source files that are copied after the apps patch
- `scripts/bootstrap.sh`: clone official upstreams and apply custom logic
- `scripts/build.sh`: configure `esp32s3-rlcd42:mlfb` and build
- `scripts/flash.sh`: flash the resulting image to the board
