{
  description = "ImmersiveVR — Real-time 2D-to-3D stereo desktop streaming for VR headsets (Linux + CUDA 13 + TensorRT 10 + FP16)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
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
          # Ensure SONAME symlinks exist (e.g. libnvinfer.so.10 -> libnvinfer.so.10.16.1)
          for f in $out/lib/lib*.so.10.*; do
            [ -e "$f" ] || continue
            base="$(basename "$f")"
            soname="$(echo "$base" | sed -E 's/\.so\.10\..*/.so.10/')"
            [ -e "$out/lib/$soname" ] || ln -s "$base" "$out/lib/$soname"
          done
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
    in
    {
      devShells.${system}.default = pkgs.mkShell {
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
          # Linux desktop capture & audio runtime tools (matching pico-connect-linux)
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
        ] ++ systemLibs;

        ORT_DYLIB_PATH = "${ortLib}/lib/libonnxruntime.so";
        GST_PLUGIN_SYSTEM_PATH_1_0 = gstPluginPath;

        shellHook = ''
          export LD_LIBRARY_PATH="${runtimeLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          echo "[ImmersiveVR nix develop] CUDA 13 + cuDNN 9 + TensorRT 10.16 + ONNX Runtime ${ortVersion}"
          echo "  ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
        '';
      };
    };
}
