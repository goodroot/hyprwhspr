{
  description = "hyprwhspr for Nix: Cohere Transcribe and Whisper.cpp, optional NVIDIA GPU";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
  inputs.nixpkgs-llama.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs, nixpkgs-llama }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      llamaPkgs = import nixpkgs-llama { inherit system; };
      backends = import ./nix/backends.nix { inherit pkgs llamaPkgs; };
      # CUDA is unfree. Only this instance allows it, and only NVIDIA's EULAs plus
      # the PyTorch wheels built against them; any other unfree package fails
      # evaluation instead of slipping in.
      cudaLicences = [ "CUDA EULA" "cuDNN EULA" "cuSPARSELt EULA" ];
      cudaWheels = [ "torch" "triton" "cuda-bindings" ];
      cudaPkgs = import nixpkgs {
        inherit system;
        config.allowUnfreePredicate = pkg:
          builtins.elem (nixpkgs.lib.getName pkg) cudaWheels
          || builtins.all
            (licence: licence.free or true || builtins.elem (licence.shortName or "") cudaLicences)
            (nixpkgs.lib.toList (pkg.meta.license or [ ]));
      };
      mkPackageWith = { extraBackends ? [ ], cudaSupport ? false }:
        (if cudaSupport then cudaPkgs else pkgs).callPackage ./nix/package.nix {
          inherit backends extraBackends cudaSupport;
          version = "0-unstable-${self.shortRev or self.dirtyShortRev or "local"}";
        };
      mkPackage = extraBackends: mkPackageWith { inherit extraBackends; };
      package = mkPackage [ ];
      cudaPackage = mkPackageWith { cudaSupport = true; };
      qwenPackage = mkPackage [ "qwen3-asr" ];
      nixosModule = import ./nix/module.nix {
        inherit mkPackageWith;
        extraBackendNames = builtins.attrNames backends;
      };
    in {
      packages.${system} = {
        hyprwhspr = package;
        hyprwhspr-qwen = qwenPackage;
        hyprwhspr-cuda = cudaPackage;
        default = package;
      };
      apps.${system} = rec {
        hyprwhspr = { type = "app"; program = "${package}/bin/hyprwhspr"; };
        default = hyprwhspr;
      };
      nixosModules.default = nixosModule;
      lib = { inherit mkPackage mkPackageWith; };
      checks.${system} = import ./nix/checks.nix {
        inherit pkgs package cudaPackage nixpkgs nixosModule system;
      };
    };
}
