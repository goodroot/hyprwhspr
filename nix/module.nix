{ mkPackageWith, extraBackendNames }:
{ config, lib, pkgs, ... }:
let
  cfg = config.services.hyprwhspr;
  defaultPackage = mkPackageWith { inherit (cfg) extraBackends cudaSupport; };
  # Reuse the canonical readiness and cleanup commands; resolve their shell
  # and PATH through Nix rather than copying another service implementation.
  template = lib.splitString "\n" (builtins.readFile ../config/systemd/hyprwhspr.service);
  directive = name: lib.removePrefix "${name}=" (lib.findFirst (lib.hasPrefix "${name}=") "" template);
  nixShell = command: builtins.replaceStrings [ "/bin/bash" " -lc " ] [ "${pkgs.bash}/bin/bash" " -c " ] command;
in {
  options.services.hyprwhspr = {
    enable = lib.mkEnableOption "hyprwhspr dictation in graphical user sessions";
    extraBackends = lib.mkOption {
      type = lib.types.listOf (lib.types.enum extraBackendNames);
      default = [ ];
      example = [ "qwen3-asr" ];
      description = ''
        Optional transcription backends to add to the package.
        Cohere Transcribe and Whisper.cpp CPU are always included. Your config.json is not changed.
      '';
    };
    cudaSupport = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Run Cohere Transcribe on an NVIDIA GPU. Adds unfree NVIDIA libraries, roughly
        9 GB on disk, and needs the NVIDIA driver. Your config.json is not changed.
      '';
    };
    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPackage;
      defaultText = lib.literalMD "the flake package with the options above";
      description = "The hyprwhspr Nix package to run.";
    };
    users = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [];
      example = [ "alice" ];
      description = "Existing users allowed to run the service and access input devices.";
    };
  };
  config = lib.mkIf cfg.enable {
    assertions = [
      { assertion = cfg.users != []; message = "services.hyprwhspr.users must contain at least one existing user."; }
      { assertion = builtins.all (user: builtins.hasAttr user config.users.users &&
          (config.users.users.${user}.isNormalUser || config.users.users.${user}.isSystemUser)) cfg.users;
        message = "services.hyprwhspr.users must name users declared in users.users."; }
      { assertion = pkgs.stdenv.hostPlatform.system == "x86_64-linux";
        message = "The hyprwhspr Nix package currently supports x86_64-linux only."; }
      {
        assertion = (cfg.extraBackends == [ ] && !cfg.cudaSupport) || cfg.package == defaultPackage;
        message = ''
          services.hyprwhspr.extraBackends and cudaSupport only apply to the default
          package. Either leave services.hyprwhspr.package unset, or build your own
          package with hyprwhspr.lib.mkPackageWith and unset both options.
        '';
      }
    ];
    # A warning, not an assertion: headless and unusual driver setups still build.
    warnings = lib.optional (cfg.cudaSupport
        && !(builtins.elem "nvidia" config.services.xserver.videoDrivers)
        && !config.hardware.nvidia.datacenter.enable)
      ''services.hyprwhspr.cudaSupport needs the NVIDIA driver: add "nvidia" to services.xserver.videoDrivers. Without it, Cohere runs on CPU.'';
    environment.systemPackages = [ cfg.package ];
    boot.kernelModules = [ "uinput" ];
    services.udev.extraRules = ''
      KERNEL=="uinput", GROUP="input", MODE="0660"
    '';
    users.groups.input = {};
    users.users = lib.genAttrs cfg.users (_: { extraGroups = [ "input" ]; });
    systemd.user.services.hyprwhspr = {
      description = "hyprwhspr stt";
      documentation = [ "https://github.com/goodroot/hyprwhspr" ];
      partOf = [ "graphical-session.target" ];
      after = [ "graphical-session.target" "pipewire.service" "wireplumber.service" ];
      wants = [ "pipewire.service" "wireplumber.service" ];
      wantedBy = [ "graphical-session.target" ];
      unitConfig = {
        ConditionUser = map (user: "|${user}") cfg.users;
        ConditionPathExists = "%E/hyprwhspr/config.json";
      };
      # Preserve host/user compositor tools without packaging a compositor.
      path = [ pkgs.coreutils pkgs.procps
        "/run/current-system/sw" "/etc/profiles/per-user/%u" "%h/.nix-profile"
      ];
      environment.PYTHONUNBUFFERED = "1";
      serviceConfig = {
        Type = "simple";
        ExecStartPre = nixShell (directive "ExecStartPre");
        ExecStart = lib.getExe cfg.package;
        ExecStopPost = nixShell (directive "ExecStopPost");
        Restart = "on-failure";
        RestartSec = 2;
        StandardOutput = "journal";
        StandardError = "journal";
      };
    };
  };
}
