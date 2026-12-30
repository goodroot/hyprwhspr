"""Start the active generation. Every launch pays for this file, so it stays small.

Commands that change the installation go on to managed_install, which holds the
lock and recovers an interrupted transaction first.
"""
import json
import os
import sys

# -I ignores PYTHONDONTWRITEBYTECODE; launching must never mutate payloads.
sys.dont_write_bytecode = True

MANAGED_COMMANDS = ('update', 'install', 'uninstall', 'setup', 'backend', 'state',
                    'systemd', 'waybar', 'noctalia', 'model', 'config')


def clean_env():
    """managed_install.clean_env, which cannot be shared: that file is also published alone."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('PYTHON', 'PIP_')) and key != 'VIRTUAL_ENV'}
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PIP_CONFIG_FILE=os.devnull, PIP_USER='0')
    env.pop('HYPRWHSPR_INSTALL_LOCK_FD', None)
    return env


def start_generation(args, generation, lock_fd=None):
    """Replace this process with the app; with a lock, run it as a child instead."""
    if not generation:
        raise RuntimeError('No managed generation. Run the bootstrap installer.')
    root = generation['root']
    env = clean_env()
    env.pop('HYPRWHSPR_RESOLVED_GENERATION', None)
    pinned = (generation.get('xdg') or {}).get('config')
    if pinned:
        env['XDG_CONFIG_HOME'] = pinned
    env.update(HYPRWHSPR_ROOT=root,
               HYPRWHSPR_BACKEND_ENV=(generation.get('backend') or generation['cli'])['path'])
    if args[:1] == ['--managed-tray']:
        script = os.path.join(root, 'config/hyprland/hyprwhspr-tray.sh')
        os.execve('/bin/bash', ['/bin/bash', script, *args[1:]], env)
    kind = 'backend' if not args or args[0] in ('test', 'transcribe') else 'cli'
    env_spec = generation.get(kind)
    if not env_spec:
        raise RuntimeError('No transcription environment. Run hyprwhspr setup.')
    env['HYPRWHSPR_GENERATION'] = json.dumps(generation)
    command = [os.path.join(env_spec['path'], 'bin/python'), '-s',
               os.path.join(root, 'lib/cli.py' if args else 'lib/main.py'), *args]
    if lock_fd is not None:
        import subprocess
        env['HYPRWHSPR_INSTALL_LOCK_FD'] = str(lock_fd)
        return subprocess.run(command, env=env, pass_fds=(lock_fd,)).returncode
    os.execve(command[0], command, env)


def main(args, generation):
    try:
        if args and args[0] in MANAGED_COMMANDS:
            from managed_install import launch
            return launch(args)
        return start_generation(args, generation)
    except (Exception, KeyboardInterrupt) as exc:
        print(f'Installation incomplete: {exc}', file=sys.stderr)
        return 1
