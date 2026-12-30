"""
Waybar integration commands for hyprwhspr
"""

import json
import os
from pathlib import Path

try:
    from ..output_control import log_info, log_success, log_warning, log_error
except ImportError:
    from output_control import log_info, log_success, log_warning, log_error

try:
    from ..installation import is_nix_install, tray_command as stable_tray_command
except ImportError:
    from installation import is_nix_install, tray_command as stable_tray_command

from ._shared import (HYPRWHSPR_ROOT, USER_HOME, _load_jsonc, _strip_jsonc,
                      _validate_hyprwhspr_root)


# ==================== Waybar Commands ====================

def waybar_command(action: str):
    """Handle waybar subcommands"""
    if action == 'install':
        if setup_waybar('install') is False:
            raise RuntimeError('Waybar installation incomplete; see the reported conflicts')
    elif action == 'remove':
        if setup_waybar('remove') is False:
            raise RuntimeError('Waybar removal incomplete; reconcile the preserved files and retry')
    elif action == 'status':
        waybar_status()
    else:
        log_error(f"Unknown waybar action: {action}")


def _module_placements(config):
    """Return (location, list) pairs containing reachable hyprwhspr placements."""
    sections = [(key, config.get(key)) for key in ('modules-left', 'modules-center', 'modules-right')]
    placements = []
    visited = set()
    while sections:
        location, section = sections.pop()
        if not isinstance(section, list):
            continue
        if 'custom/hyprwhspr' in section:
            placements.append((location, section))
        for module in section:
            if isinstance(module, str) and module.startswith('group/') and module not in visited:
                visited.add(module)
                group = config.get(module)
                if isinstance(group, dict):
                    sections.append((f'{module}.modules', group.get('modules')))
    return placements


def _includes(config) -> list:
    """The include list; Waybar also accepts a single path string."""
    include = config.get('include', [])
    return [include] if isinstance(include, str) else include


def _module_placed(config) -> bool:
    """True when custom/hyprwhspr is reachable from a bar section."""
    return bool(_module_placements(config))


def _setup_waybar(mode: str = 'install'):
    """Setup or remove waybar integration"""
    if mode == 'install':
        log_info("Setting up Waybar integration...")
    else:
        log_info("Removing Waybar integration...")
    
    # Validate HYPRWHSPR_ROOT
    if not _validate_hyprwhspr_root():
        return False
    
    # Validate required files exist
    tray_script = Path(HYPRWHSPR_ROOT) / 'config' / 'hyprland' / 'hyprwhspr-tray.sh'
    css_file = Path(HYPRWHSPR_ROOT) / 'config' / 'waybar' / 'hyprwhspr-style.css'
    
    if not tray_script.exists():
        log_error(f"Tray script not found: {tray_script}")
        return False
    
    if not css_file.exists():
        log_error(f"Waybar CSS not found: {css_file}")
        return False
    
    config_home = Path(os.environ.get('XDG_CONFIG_HOME', USER_HOME / '.config'))
    waybar_config = config_home / 'waybar' / 'config.jsonc'
    waybar_style = config_home / 'waybar' / 'style.css'
    user_module_config = config_home / 'waybar' / 'hyprwhspr-module.jsonc'
    
    if mode == 'install':
        tray_command = stable_tray_command(HYPRWHSPR_ROOT)
        if tray_command is None:
            return False
    if os.environ.get('HYPRWHSPR_GENERATION') or is_nix_install():
        # Release and store paths change on update; import a copy instead.
        css_target = user_module_config.parent / 'hyprwhspr-style.css'
        if mode == 'install':
            css_target.parent.mkdir(parents=True, exist_ok=True)
            from managed_install import atomic_text
            atomic_text(css_target, css_file.read_text(encoding='utf-8'))
        css_file = css_target

    if mode == 'install':
        # Create waybar config directory
        waybar_config.parent.mkdir(parents=True, exist_ok=True)
        
        # Create basic waybar config if it doesn't exist
        if not waybar_config.exists():
            log_info("Creating basic Waybar config...")
            basic_config = {
                "layer": "top",
                "position": "top",
                "height": 30,
                "modules-left": ["hyprland/workspaces"],
                "modules-center": ["hyprland/window"],
                "modules-right": ["custom/hyprwhspr", "clock", "tray"],
                "include": [str(user_module_config)]
            }
            with open(waybar_config, 'w', encoding='utf-8') as f:
                json.dump(basic_config, f, indent=2)
            log_success("Created basic Waybar config")
        
        # Create user module config
        module_config = {
            "custom/hyprwhspr": {
                "format": "{}",
                "exec": f"{tray_command} watch",
                "restart-interval": 5,
                "return-type": "json",
                "exec-on-event": False,
                "on-click": f"{tray_command} record",
                "on-click-right": f"{tray_command} restart",
                "tooltip": True
            }
        }
        
        with open(user_module_config, 'w', encoding='utf-8') as f:
            json.dump(module_config, f, indent=2)
        
        # Update main waybar config
        try:
            with open(waybar_config, 'r', encoding='utf-8') as f:
                original = f.read()
            config = json.loads(_strip_jsonc(original))
            needs_include = str(user_module_config) not in _includes(config)
            needs_module = not _module_placed(config)
            
            # Add include if not present
            config['include'] = _includes(config)
            if needs_include:
                config['include'].append(str(user_module_config))
            
            # Add module to modules-right if not present
            if 'modules-right' not in config:
                config['modules-right'] = []
            
            if needs_module:
                # Try to insert after group/tray-expander
                try:
                    tray_index = config['modules-right'].index('group/tray-expander')
                    config['modules-right'].insert(tray_index + 1, 'custom/hyprwhspr')
                except ValueError:
                    # group/tray-expander not found, append to end
                    config['modules-right'].append('custom/hyprwhspr')
            
            if not needs_include and not needs_module:
                log_info("Waybar config already includes hyprwhspr")
            elif _strip_jsonc(original) != original:
                # Rewriting would drop the user's comments; ask for the edit instead.
                # The supporting files are installed safely; status will report
                # partial configuration until the user adds these entries.
                log_warning(f"{waybar_config} has comments, so it was left unchanged. Add:")
                if needs_include:
                    print(f'  "include": ["{user_module_config}"]')
                if needs_module:
                    print('  "custom/hyprwhspr" to "modules-right"')
            else:
                with open(waybar_config, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2, separators=(',', ': '), ensure_ascii=False)
                log_success("Waybar config updated")
        except json.JSONDecodeError as e:
            log_error(f"Failed to parse waybar config.jsonc (after stripping comments): {e}")
            log_error("Please check your config.jsonc for JSON syntax errors.")
            return False
        except IOError as e:
            log_error(f"Failed to read/write waybar config: {e}")
            return False
        
        # Add CSS import
        if waybar_style.exists():
            with open(waybar_style, 'r', encoding='utf-8') as f:
                css_content = f.read()
            
            import_line = f'@import "{css_file}";'
            
            if import_line not in css_content:
                with open(waybar_style, 'w', encoding='utf-8') as f:
                    f.write(import_line + '\n' + css_content)
                log_success("CSS import added to waybar style.css")
            else:
                log_info("CSS import already present")
        else:
            log_warning("No waybar style.css found - user will need to add CSS import manually")
        
        log_success("Waybar integration installed")
    
    elif mode == 'remove':
        # Remove from config
        if waybar_config.exists():
            try:
                with open(waybar_config, 'r', encoding='utf-8') as f:
                    original = f.read()
                config = json.loads(_strip_jsonc(original))
                has_include = str(user_module_config) in _includes(config)
                placements = _module_placements(config)
                
                # Remove from include
                if has_include:
                    config['include'] = _includes(config)
                    config['include'].remove(str(user_module_config))
                    if not config['include']:
                        del config['include']

                # Remove every occurrence from all reachable sections and groups.
                for _, section in placements:
                    section[:] = [module for module in section if module != 'custom/hyprwhspr']
                
                if (has_include or placements) and _strip_jsonc(original) != original:
                    # Rewriting would drop the user's comments; ask for the edit instead.
                    log_warning(f"{waybar_config} has comments, so it was left unchanged. Remove:")
                    if has_include:
                        print(f'  "{user_module_config}" from "include"')
                    for location, _ in placements:
                        print(f'  "custom/hyprwhspr" from "{location}"')
                    # Keep the referenced module and its styling until the user
                    # removes these entries and retries removal.
                    return False
                elif has_include or placements:
                    with open(waybar_config, 'w', encoding='utf-8') as f:
                        json.dump(config, f, indent=2, ensure_ascii=False)
                    log_success("Removed from waybar config")
            except json.JSONDecodeError as e:
                log_error(f"Failed to parse waybar config.jsonc (after stripping comments): {e}")
                log_error("Please check your config.jsonc for JSON syntax errors.")
                return False
            except IOError as e:
                log_error(f"Failed to read/write waybar config: {e}")
                return False
        
        # Remove module config file
        if user_module_config.exists():
            user_module_config.unlink()
            log_success("Removed waybar module config")
        
        # Remove CSS import
        if waybar_style.exists():
            try:
                with open(waybar_style, 'r', encoding='utf-8') as f:
                    css_content = f.read()
                
                import_line = f'@import "{css_file}";'
                if import_line in css_content:
                    # Remove with newline
                    css_content = css_content.replace(import_line + '\n', '')
                    # Remove without newline (in case it's at the end)
                    css_content = css_content.replace(import_line, '')
                    
                    with open(waybar_style, 'w', encoding='utf-8') as f:
                        f.write(css_content)
                    log_success("Removed CSS import")
            except IOError as e:
                log_error(f"Failed to remove CSS import: {e}")

        if is_nix_install() and not os.environ.get('HYPRWHSPR_GENERATION'):
            # Last, so a removal that stops early keeps the file style.css imports.
            # Managed installs remove it through edit_files ownership.
            css_file.unlink(missing_ok=True)
    
    return True


def waybar_status():
    """Check if waybar is configured"""
    config_home = Path(os.environ.get('XDG_CONFIG_HOME', USER_HOME / '.config'))
    waybar_config = config_home / 'waybar' / 'config.jsonc'
    user_module_config = config_home / 'waybar' / 'hyprwhspr-module.jsonc'
    
    if not waybar_config.exists():
        log_warning("Waybar config not found")
        return False
    
    try:
        config = _load_jsonc(waybar_config)
        
        has_module = _module_placed(config)
        has_include = str(user_module_config) in _includes(config)
        has_module_file = user_module_config.exists()
        
        if has_module and has_include and has_module_file:
            log_success("Waybar is configured for hyprwhspr")
            return True
        else:
            log_warning("Waybar is partially configured")
            if not has_module:
                log_info("  - Module not in the bar")
            if not has_include:
                log_info("  - Module config not in include")
            if not has_module_file:
                log_info("  - Module config file missing")
            return False
    except json.JSONDecodeError as e:
        log_error(f"Failed to parse waybar config.jsonc (after stripping comments): {e}")
        return False
    except IOError as e:
        log_error(f"Failed to check waybar status: {e}")
        return False


def setup_waybar(mode: str = 'install'):
    if not os.environ.get('HYPRWHSPR_GENERATION'):
        return _setup_waybar(mode)
    from managed_integrations import edit_files
    base = Path(os.environ.get('XDG_CONFIG_HOME', USER_HOME / '.config')) / 'waybar'
    shared = [base / 'config.jsonc', base / 'style.css']
    paths = shared + [base / 'hyprwhspr-module.jsonc', base / 'hyprwhspr-style.css']
    removal = {}
    with edit_files(paths, shared, mode, removal=removal) as proceed:
        if proceed:
            return _setup_waybar(mode)
    return removal.get('complete', False) if mode == 'remove' else False
