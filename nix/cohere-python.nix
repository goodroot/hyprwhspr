# Keep this source revision aligned with requirements-cohere-transcribe.txt.
# The wheel pins bridge dependencies newer than the locked nixpkgs, on x86_64 only.
{ lib, python313, fetchurl, autoPatchelfHook, stdenv, unzip }:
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
    in {
      torch = prev.torch.override { cudaSupport = false; rocmSupport = false; };
      click = wheel "click" [ ];
      httpcore2 = wheel "httpcore2" [ final.certifi final.h11 ];
      httpx2 = wheel "httpx2" [ final.anyio final.certifi final.httpcore2 final.idna ];
      hf-xet = wheel "hf-xet" [ ];
      huggingface-hub = wheel "huggingface-hub" (with final; [
        click filelock fsspec hf-xet httpx2 packaging pyyaml tqdm typing-extensions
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
