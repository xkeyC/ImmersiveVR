{
  description = "ImmersiveVR — Real-time 2D-to-3D stereo desktop streaming for VR headsets (Linux + CUDA 13 + TensorRT 10 + FP16)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";

      mkPackages = pkgs:
        let
          lib = pkgs.lib;

          # ONNX Runtime 1.30.0 GPU (CUDA 13 + TensorRT 10 provider)
          ortVersion = "1.30.0";
          ortLib = pkgs.stdenvNoCC.mkDerivation {
            pname = "onnxruntime-gpu-cuda13";
            version = ortVersion;
            src = pkgs.fetchurl {
              url = "https://github.com/microsoft/onnxruntime/releases/download/v${ortVersion}/onnxruntime-linux-x64-gpu_cuda13-${ortVersion}.tgz";
              sha256 = "382d79133112388cf94ce5855789b7c9bef12bef76a08b6b277e5a317213adcd";
            };
            dontFixup = true;
            installPhase = ''
              mkdir -p $out/lib
              cp -a lib/libonnxruntime.so* $out/lib/
              cp -a lib/libonnxruntime_providers_*.so $out/lib/
              if [ ! -e "$out/lib/libonnxruntime.so" ]; then
                ln -s "libonnxruntime.so.${ortVersion}" "$out/lib/libonnxruntime.so"
              fi
              if [ ! -e "$out/lib/libonnxruntime.so.1" ]; then
                ln -s "libonnxruntime.so.${ortVersion}" "$out/lib/libonnxruntime.so.1"
              fi
            '';
          };

          # TensorRT 10.16.1.11 CUDA 13 runtime/builder libs (matches ORT 1.30 libnvinfer.so.10 / libnvonnxparser.so.10)
          tensorrt10Libs = pkgs.stdenvNoCC.mkDerivation {
            pname = "tensorrt-cu13-libs";
            version = "10.16.1.11";
            src = pkgs.fetchurl {
              url = "https://pypi.nvidia.com/tensorrt-cu13-libs/tensorrt_cu13_libs-10.16.1.11-py3-none-manylinux_2_28_x86_64.whl";
              sha256 = "91142c8ab3c58bed213cf1a563a6eb4e4f0ac529d05b5f909073acece0e3b712";
            };
            nativeBuildInputs = [ pkgs.unzip ];
            dontUnpack = true;
            dontFixup = true;
            installPhase = ''
              mkdir -p $out/lib work
              unzip -q "$src" -d work
              find work -type f -name '*.so*' -exec cp -a {} $out/lib/ \;
              find work -type l -name '*.so*' -exec cp -a {} $out/lib/ \;
              for f in $out/lib/lib*.so.10.*; do
                [ -e "$f" ] || continue
                base="$(basename "$f")"
                soname="$(echo "$base" | sed -E 's/\.so\.10\..*/.so.10/')"
                [ -e "$out/lib/$soname" ] || ln -s "$base" "$out/lib/$soname"
              done
            '';
          };

          # Pre-exported models bundle (models-v0.0.2: Pico 1024x576 & 770x434 FP16 + DAV2S + iw3)
          models = pkgs.stdenvNoCC.mkDerivation {
            pname = "immersive-vr-models";
            version = "0.0.2";
            src = pkgs.fetchurl {
              url = "https://github.com/xkeyC/ImmersiveVR/releases/download/models-v0.0.2/ImmersiveVR-models-v0.0.2.zip";
              sha256 = "5ab347eb23e9c7ba9ccad18fc75a1fa4541390a6e7812a490e4b22d22c087170";
            };
            nativeBuildInputs = [ pkgs.unzip ];
            dontUnpack = true;
            dontFixup = true;
            installPhase = ''
              mkdir -p $out
              unzip -q "$src" -d "$out"
            '';
          };

          cudaLibs = with pkgs.cudaPackages; [
            (lib.getLib cuda_cudart)
            (lib.getLib libcublas)
            (lib.getLib libcurand)
            (lib.getLib libcufft)
            (lib.getLib cuda_nvrtc)
            (lib.getLib cudnn)
          ];

          systemLibs = with pkgs; [
            stdenv.cc.cc.lib
            zlib
            wayland
            libx11
            libxrandr
            libGL
            dbus
            pipewire
            vulkan-loader
            openxr-loader
            libuuid
          ];

          allRuntimeLibs = [
            ortLib
            tensorrt10Libs
          ] ++ cudaLibs ++ systemLibs;

          gstPluginPath = lib.makeSearchPath "lib/gstreamer-1.0" (with pkgs; [
            pipewire
            gst_all_1.gstreamer.out
            gst_all_1.gst-plugins-base
            gst_all_1.gst-plugins-good
            gst_all_1.gst-plugins-bad
            gst_all_1.gst-plugins-ugly
            gst_all_1.gst-libav
          ]);

          runtimeLibPath = "/run/opengl-driver/lib:${lib.makeLibraryPath allRuntimeLibs}";

          runtimeToolsPath = lib.makeBinPath (with pkgs; [
            pulseaudio
            pipewire
            xrandr
            fontconfig
          ]);

          immersive-vr-unwrapped = pkgs.rustPlatform.buildRustPackage {
            pname = "immersive-vr-unwrapped";
            version = "0.0.2";
            src = lib.cleanSourceWith {
              src = self;
              filter = path: type:
                let
                  rel = lib.removePrefix (toString self + "/") (toString path);
                in
                !(lib.hasPrefix "android" rel
                  || lib.hasPrefix ".github" rel
                  || lib.hasPrefix "docs" rel);
            };
            cargoLock.lockFile = ./Cargo.lock;
            nativeBuildInputs = [ pkgs.pkg-config ];
            cargoBuildFlags = [
              "-p"
              "immersive-vr"
              "--bins"
              "-p"
              "ivr-pcvr"
            ];
            doCheck = false;
            postInstall = ''
              mkdir -p $out/libexec
              mv $out/bin/immersive-vr $out/libexec/immersive-vr
              mv $out/bin/ivr-kms-fd $out/libexec/ivr-kms-fd
              mv $out/bin/ivr-pcvr $out/libexec/ivr-pcvr
              rmdir $out/bin || true
            '';
          };

          makeRunner = binName: extraDefaults:
            pkgs.writeShellScript binName ''
              set -euo pipefail
              export ORT_DYLIB_PATH="''${ORT_DYLIB_PATH:-${ortLib}/lib/libonnxruntime.so}"
              export LD_LIBRARY_PATH="${runtimeLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              export GST_PLUGIN_SYSTEM_PATH_1_0="${gstPluginPath}''${GST_PLUGIN_SYSTEM_PATH_1_0:+:$GST_PLUGIN_SYSTEM_PATH_1_0}"
              export PATH="''${PATH:+$PATH:}${runtimeToolsPath}"

              if [ -z "''${IVR_KMS_HELPER:-}" ] && [ -x /run/wrappers/bin/ivr-kms-fd ]; then
                export IVR_KMS_HELPER=/run/wrappers/bin/ivr-kms-fd
              fi

              # Populate writable model & TLS directories under XDG_DATA_HOME so TensorRT
              # can persist its compiled engine cache next to the symlinked .onnx models.
              DATA_DIR="''${XDG_DATA_HOME:-$HOME/.local/share}/immersive-vr"
              mkdir -p "$DATA_DIR/models/depth" "$DATA_DIR/models/stereo" "$DATA_DIR/tls"
              for f in ${models}/models/depth/*.onnx; do
                [ -e "$f" ] || continue
                ln -sf "$f" "$DATA_DIR/models/depth/$(basename "$f")"
              done
              for f in ${models}/models/stereo/*.onnx; do
                [ -e "$f" ] || continue
                ln -sf "$f" "$DATA_DIR/models/stereo/$(basename "$f")"
              done

              has_flag() {
                local target="$1"
                shift
                for arg in "$@"; do
                  case "$arg" in
                    "$target"|"$target"=*) return 0 ;;
                  esac
                done
                return 1
              }

              EXTRA=()
              if ! has_flag --models "$@"; then
                EXTRA+=(--models "$DATA_DIR/models/depth")
              fi
              if ! has_flag --stereo-models "$@"; then
                EXTRA+=(--stereo-models "$DATA_DIR/models/stereo")
              fi
              ${extraDefaults}

              exec "${immersive-vr-unwrapped}/libexec/${binName}" "''${EXTRA[@]}" "$@"
            '';

          immersive-vr = pkgs.symlinkJoin {
            name = "immersive-vr-0.0.2";
            paths = [
              (pkgs.runCommand "immersive-vr-wrappers" { } ''
                mkdir -p $out/bin $out/libexec
                ln -s ${makeRunner "immersive-vr" ''
                  if ! has_flag --tls-dir "$@"; then
                    EXTRA+=(--tls-dir "$DATA_DIR/tls")
                  fi
                ''} $out/bin/immersive-vr
                ln -s ${makeRunner "ivr-pcvr" ""} $out/bin/ivr-pcvr
                ln -s ${immersive-vr-unwrapped}/libexec/ivr-kms-fd $out/libexec/ivr-kms-fd
              '')
            ];
            passthru = {
              inherit ortLib tensorrt10Libs models immersive-vr-unwrapped;
            };
          };
        in
        {
          default = immersive-vr;
          inherit immersive-vr immersive-vr-unwrapped models ortLib tensorrt10Libs;
          inherit systemLibs gstPluginPath runtimeLibPath ortVersion;
        };

      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          android_sdk.accept_license = true;
        };
      };
      built = mkPackages pkgs;

      # Android SDK / NDK toolchain (same versions as droiddeck-dev for Nix store cache reuse)
      ndkVersion = "30.0.16248370";
      buildToolsVersion = "35.0.1";
      android = pkgs.androidenv.composeAndroidPackages {
        platformVersions = [ "34" ];
        buildToolsVersions = [ "34.0.0" "35.0.0" buildToolsVersion ];
        cmakeVersions = [ "3.22.1" ];
        includeNDK = true;
        ndkVersions = [ ndkVersion ];
        includeEmulator = false;
        includeSystemImages = false;
        includeSources = false;
      };
      androidSdk = "${android.androidsdk}/libexec/android-sdk";
    in
    {
      packages.${system} = {
        inherit (built) default immersive-vr immersive-vr-unwrapped models ortLib tensorrt10Libs;
      };

      nixosModules.default = { config, lib, pkgs, ... }:
        let
          cfg = config.programs.immersive-vr;
          pkgSet = mkPackages pkgs;
        in
        {
          options.programs.immersive-vr = {
            enable = lib.mkEnableOption "ImmersiveVR real-time 2D-to-3D VR desktop streaming server and OpenXR PCVR client";

            package = lib.mkOption {
              type = lib.types.package;
              default = pkgSet.default;
              description = "ImmersiveVR package providing immersive-vr, ivr-pcvr, models, and runtime libraries.";
            };

            capSysAdmin = lib.mkOption {
              type = lib.types.bool;
              default = true;
              description = "Install security.wrappers.ivr-kms-fd with cap_sys_admin+ep for zero-copy DRM/KMS + HDR10 capture.";
            };

            openFirewall = lib.mkOption {
              type = lib.types.bool;
              default = true;
              description = "Open TCP/UDP port in the firewall for ImmersiveVR streaming and LAN discovery.";
            };

            port = lib.mkOption {
              type = lib.types.port;
              default = 13256;
              description = "TCP/UDP listen port for immersive-vr.";
            };

            extraArgs = lib.mkOption {
              type = lib.types.listOf lib.types.str;
              default = [ ];
              description = "Extra command-line arguments passed to immersive-vr in the systemd user service.";
            };

            autoStart = lib.mkOption {
              type = lib.types.bool;
              default = false;
              description = "Automatically start the immersive-vr systemd user service on graphical session login.";
            };
          };

          config = lib.mkIf cfg.enable {
            environment.systemPackages = [ cfg.package ];

            security.wrappers.ivr-kms-fd = lib.mkIf cfg.capSysAdmin {
              owner = "root";
              group = "root";
              capabilities = "cap_sys_admin+ep";
              source = "${cfg.package}/libexec/ivr-kms-fd";
            };

            networking.firewall = lib.mkIf cfg.openFirewall {
              allowedTCPPorts = [ cfg.port ];
              allowedUDPPorts = [ cfg.port ];
            };

            systemd.user.services.immersive-vr = {
              description = "ImmersiveVR 2D-to-3D VR desktop streaming server";
              after = [ "graphical-session.target" "pipewire.service" ];
              partOf = [ "graphical-session.target" ];
              wantedBy = lib.optionals cfg.autoStart [ "graphical-session.target" ];
              serviceConfig = {
                ExecStart = "${cfg.package}/bin/immersive-vr --listen 0.0.0.0:${toString cfg.port}${lib.optionalString (cfg.extraArgs != [ ]) " ${lib.escapeShellArgs cfg.extraArgs}"}";
                Restart = "on-failure";
                RestartSec = 3;
              };
            };
          };
        };

      devShells.${system} = {
        default = pkgs.mkShell {
          packages = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            gcc
            pkg-config
            python3
            cudaPackages.cuda_nvcc
            cudaPackages.cuda_cudart
            cudaPackages.cccl
            wf-recorder
            bubblewrap
            ffmpeg-full
            pipewire
            pulseaudio
            gst_all_1.gstreamer
            gst_all_1.gst-plugins-base
            gst_all_1.gst-plugins-good
            gst_all_1.gst-plugins-bad
            gst_all_1.gst-plugins-ugly
            gst_all_1.gst-libav
            xrandr
          ] ++ built.systemLibs;

          ORT_DYLIB_PATH = "${built.ortLib}/lib/libonnxruntime.so";
          GST_PLUGIN_SYSTEM_PATH_1_0 = built.gstPluginPath;

          shellHook = ''
            export LD_LIBRARY_PATH="${built.runtimeLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "[ImmersiveVR nix develop] CUDA 13 + cuDNN 9 + TensorRT 10.16 + ONNX Runtime ${built.ortVersion} + OpenXR/Vulkan"
            echo "  ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
          '';
        };

        android = pkgs.mkShellNoCC {
          packages = with pkgs; [
            jdk17
            android.androidsdk
            rustup
            cargo-ndk
            gcc
            pkg-config
            python3
            unzip
            zip
            which
            android-tools
          ];

          ANDROID_HOME = androidSdk;
          ANDROID_SDK_ROOT = androidSdk;
          ANDROID_NDK_ROOT = "${androidSdk}/ndk/${ndkVersion}";
          JAVA_HOME = "${pkgs.jdk17}/lib/openjdk";

          shellHook = ''
            for v in $(env | grep -oE '^(CC|CXX|CPP|AR|AS|LD|NM|OBJCOPY|OBJDUMP|RANLIB|READELF|SIZE|STRINGS|STRIP)(_FOR_[A-Z]+)?=' | tr -d =); do
              unset "$v"
            done
            shim="$HOME/.cache/immersivevr-android/$(basename ${android.androidsdk})"
            if [ ! -e "$shim/.complete" ]; then
              [ -e "$shim" ] && chmod -R u+w "$shim" && rm -rf "$shim"
              mkdir -p "$shim/build-tools"
              for entry in ${androidSdk}/*; do
                [ "$(basename "$entry")" = build-tools ] || ln -s "$entry" "$shim/$(basename "$entry")"
              done
              for version in ${androidSdk}/build-tools/*; do
                dir="$shim/build-tools/$(basename "$version")"
                cp -rs "$(readlink -f "$version")" "$dir"
                chmod -R u+w "$dir"
                rm -f "$dir/apksigner"
                printf '#!/bin/sh\nexec %s -jar %s "$@"\n' "${pkgs.jdk17}/bin/java" \
                  "$(readlink -f "$version")/lib/apksigner.jar" > "$dir/apksigner"
                chmod +x "$dir/apksigner"
              done
              touch "$shim/.complete"
            fi
            export ANDROID_HOME="$shim" ANDROID_SDK_ROOT="$shim"
            export GRADLE_OPTS="''${GRADLE_OPTS:-} -Dorg.gradle.project.android.aapt2FromMavenOverride=${androidSdk}/build-tools/${buildToolsVersion}/aapt2"
            export RUSTUP_HOME="''${RUSTUP_HOME:-$HOME/.rustup}"
            export PATH="$HOME/.cargo/bin:$PATH"
            echo "[ImmersiveVR Android OpenXR] SDK 34 + NDK ${ndkVersion} + cargo-ndk + JDK 17"
          '';
        };
      };
    };
}
