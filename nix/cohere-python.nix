# Keep this source revision aligned with requirements-cohere-transcribe.txt.
# The wheel pins bridge dependencies newer than the locked nixpkgs, on x86_64 only.
{ lib, python313, fetchurl, autoPatchelfHook, stdenv, unzip, cudaSupport ? false }:
let
  pins = builtins.fromJSON (builtins.readFile ./cohere-python-pins.json);
  revision = "4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0";
  manifest = builtins.readFile ../requirements-cohere-transcribe.txt;
in
assert lib.assertMsg (lib.hasInfix "transformers @ https://github.com/huggingface/transformers/archive/${revision}.zip" manifest)
  "Nix Transformers revision must match requirements-cohere-transcribe.txt";
python313.override {
  packageOverrides = final: prev:
    let
      wheel = name: dependencies: final.buildPythonPackage {
        pname = name;
        inherit (pins.${name}) version;
        format = "wheel";
        src = fetchurl { inherit (pins.${name}) url hash; };
        inherit dependencies;
        nativeBuildInputs = [ autoPatchelfHook ];
        buildInputs = [ stdenv.cc.cc.lib ];
        doCheck = false;
        pythonImportsCheck = [ (builtins.replaceStrings [ "-" ] [ "_" ] name) ];
      };
      # Hub's Click 8.4 stays out of the set: overriding click rehashes torch via fsspec's tests.
      click84 = wheel "click" [ ];
    in {
      # torch-bin is the upstream CUDA wheel at the same version. Building torch
      # with cudaSupport takes hours and is not in cache.nixos.org.
      torch = if cudaSupport then prev.torch-bin
        else prev.torch.override { cudaSupport = false; rocmSupport = false; };
      # Hub requires Click 8.4, which breaks nixpkgs' Typer 0.24. Typer 0.29
      # bundles its CLI implementation. Retain the upstream source test checks.
      typer = prev.typer.overridePythonAttrs (old: {
        version = "0.29.3";
        src = fetchurl {
          url = "https://files.pythonhosted.org/packages/f4/8f/4583099c74623e04610d9df01ff58a9217935e88fdbd4b14167ebe99c134/typer-0.29.3.tar.gz";
          hash = "sha256-gYmlO7loTcVR4LYecZBLMjIUiE8usUv+caqFmumA0Qo=";
        };
        dependencies = with final; [ annotated-doc pydantic rich shellingham ];
        preCheck = (old.preCheck or "") + ''
          # Subprocess tests import tests.utils; keep diagnostics wide enough
          # that temporary paths do not wrap the asserted error messages.
          export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
          export COLUMNS=160
          export TERM=xterm-256color
          unset NO_COLOR
        '';
      });
      httpcore2 = wheel "httpcore2" [ final.certifi final.h11 ];
      httpx2 = wheel "httpx2" [ final.anyio final.certifi final.httpcore2 final.idna ];
      hf-xet = wheel "hf-xet" [ ];
      huggingface-hub = wheel "huggingface-hub" (with final; [
        click84 filelock fsspec hf-xet httpx2 packaging pyyaml tqdm typing-extensions
      ]);
      # Cohere loads tokenizer assets locally from the pinned cached snapshot.
      # Tokenizers' published Hub upper bound excludes the Hub 2 required here;
      # checks.nix imports this combination with the actual Cohere V2 classes.
      tokenizers = (wheel "tokenizers" [ final.huggingface-hub ]).overridePythonAttrs {
        pythonRelaxDeps = [ "huggingface-hub" ];
      };
      kernels = wheel "kernels" (with final; [ huggingface-hub packaging pyyaml tomlkit ]);
      safetensors = wheel "safetensors" [ ];
      transformers = final.buildPythonPackage {
        pname = "transformers";
        version = "5.28.0.dev0";
        pyproject = true;
        src = fetchurl {
          name = "transformers-${revision}.zip";
          url = "https://codeload.github.com/huggingface/transformers/zip/${revision}";
          hash = "sha256-mXckqjsFV763UccYDmi/RUkVUwOBpYZYm2JilxeHVrI=";
        };
        nativeBuildInputs = [ unzip ];
        build-system = [ final.setuptools ];
        dependencies = with final; [
          huggingface-hub numpy packaging pyyaml regex safetensors tokenizers tqdm typer kernels
        ];
        doCheck = false; # Upstream tests require network/models; checks.nix imports V2.
        pythonImportsCheck = [ "transformers" ];
      };
    };
}
