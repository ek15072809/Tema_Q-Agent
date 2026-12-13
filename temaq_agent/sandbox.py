"""Sandbox filter -- the only thing between the agent and your filesystem."""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import List, Optional, Tuple

_DANGEROUS_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\brm\s+-[rRfF]+\s+/(\s|$)"),        "rm -rf on root filesystem"),
    (re.compile(r"\brm\s+-[rRfF]+\s+/\*"),             "rm -rf on root filesystem"),
    (re.compile(r"\brm\s+-[rRfF]+\s+~(\s|$)"),         "rm -rf on home directory"),
    (re.compile(r"\brm\s+-[rRfF]+\s+\$HOME"),          "rm -rf on home directory"),
    (re.compile(r"\bsudo\b"),                          "sudo escalation"),
    (re.compile(r"\bsu\s+"),                           "switch-user escalation"),
    (re.compile(r"\bmkfs\b"),                          "filesystem reformat"),
    (re.compile(r"\bdd\b.*\bof=/dev/(sd|nvme|hd)"),    "raw write to disk device"),
    (re.compile(r">\s*/dev/sd[a-z]"),                  "direct write to disk device"),
    (re.compile(r":\(\)\s*\{.*\};\s*:"),               "fork bomb"),
    (re.compile(r"\bsh\s+-c\s+.*:\(\)\s*\{"),          "fork bomb (via sh -c)"),
    (re.compile(r"\bchmod\s+-R\s+0?777\s+/(?:\s|$)"),  "recursive 777 on root"),
    (re.compile(r"\bchown\s+-R\s+.*\s+/(?:\s|$)"),     "recursive chown on root"),
    (re.compile(r"\bcurl\b[^|]*\|\s*(sh|bash)\b"),     "curl | sh remote exec"),
    (re.compile(r"\bwget\b[^|]*\|\s*(sh|bash)\b"),     "wget | sh remote exec"),
    (re.compile(r"\bshutdown\b"),                      "system shutdown"),
    (re.compile(r"\breboot\b"),                        "system reboot"),
    (re.compile(r"\bhalt\b"),                          "system halt"),
    (re.compile(r"\bsystemctl\s+(stop|disable|mask)\b"),"critical service disable"),
    (re.compile(r"\biptables\s+-F\b"),                 "flush firewall rules"),
    (re.compile(r"\bufw\s+disable\b"),                 "disable firewall"),
    (re.compile(r"\b>\s*/dev/mem\b"),                  "write to /dev/mem"),
    (re.compile(r"\bnsenter\b"),                       "namespace escape"),
    (re.compile(r"\bunshare\b.*--pid"),                "pid namespace escape"),
    (re.compile(r"\bmount\b.*\s+/\s"),                 "remount root"),
    (re.compile(r"\bkillall\b.*-9"),                   "killall -9 mass kill"),
    (re.compile(r"\bpkill\b.*-9"),                     "pkill -9 mass kill"),
    (re.compile(r"\becho\b.*>\s*/proc/sys/kernel/"),   "kernel sysctl write"),
    (re.compile(r"\b/dev/kmem\b"),                     "kernel memory access"),

    # --- v16.0.0: strengthened sandbox filter ---------------------------
    # The original filter only caught a small set of catastrophic
    # commands.  This expansion adds coverage for:
    #   * rm -rf on the current directory / parent / wildcard
    #   * rm -rf on common system paths (etc, var, usr, boot, lib, bin)
    #   * destructive writes to shell rc / SSH / cron / etc files
    #   * Windows-specific mass-delete commands (del /s, rmdir /s, format)
    #   * registry edits (reg add/del on HKLM, HKCU)
    #   * diskpart / format / fdisk / wipefs
    #   * git push --force to main / master
    #   * find ... -delete on /
    #   * tar -xzf ... -C / (extract to root)
    #   * chmod 777 on home, .ssh, ~/.gnupg
    #   * overwriting passwd / shadow / sudoers / fstab
    #   * disabling SELinux / AppArmor
    #   * reverse shells and bind shells
    #   * cloud CLI destructive ops (aws, gcloud, az)
    #   * container / k8s destructive ops
    #   * package manager removal of critical system packages
    # The goal is to err on the side of caution for any command that
    # could plausibly brick the user's machine, leak credentials, or
    # wipe system files.  Normal development commands (ls, cat, grep,
    # mkdir, git commit, etc.) are unaffected.

    # rm -rf variants targeting cwd / parent / wildcard
    (re.compile(r"\brm\s+-[rRfF]+\s+\.(?:\s|$)"),       "rm -rf on current directory"),
    (re.compile(r"\brm\s+-[rRfF]+\s+\.\.(?:\s|$|/)"),    "rm -rf on parent directory"),
    (re.compile(r"\brm\s+-[rRfF]+\s+\*(?:\s|$)"),        "rm -rf wildcard delete"),
    (re.compile(r"\brm\s+-[rRfF]+\s+\*/$"),              "rm -rf wildcard directory delete"),

    # rm -rf on critical system paths
    (re.compile(r"\brm\s+-[rRfF]+\s+/(?:etc|var|usr|boot|lib|lib64|bin|sbin|opt|root|proc|sys|dev)(?:/|\s|$)"),
     "rm -rf on critical system directory"),
    (re.compile(r"\brm\s+-[rRfF]+\s+/(?:etc|var|usr|boot|lib|lib64|bin|sbin|opt|root)\b"),
     "rm -rf on critical system directory"),

    # rm -rf on Windows user folders and drive roots
    (re.compile(r"\brm\s+-[rRfF]+\s+[Cc]:[/\\](?:\s|$)"),       "rm -rf on Windows drive root"),
    (re.compile(r"\brm\s+-[rRfF]+\s+[Cc]:[/\\]Users\b"),          "rm -rf on Windows Users folder"),
    (re.compile(r"\brm\s+-[rRfF]+\s+[Cc]:[/\\]Windows\b"),        "rm -rf on Windows system folder"),

    # Shell-config / credential file overwrites
    (re.compile(r">\s*~?/?\.bashrc\b"),                "overwrite .bashrc"),
    (re.compile(r">\s*~?/?\.zshrc\b"),                 "overwrite .zshrc"),
    (re.compile(r">\s*~?/?\.profile\b"),               "overwrite .profile"),
    (re.compile(r">\s*~?/?\.bash_profile\b"),          "overwrite .bash_profile"),
    (re.compile(r">\s*~?/?\.ssh/authorized_keys\b"),   "overwrite SSH authorized_keys"),
    (re.compile(r">\s*~?/?\.ssh/id_\w+\b"),            "overwrite SSH private key"),
    (re.compile(r">\s*~?/?\.ssh/config\b"),            "overwrite SSH config"),
    (re.compile(r">\s*~?/?\.gnupg\b"),                 "write to GnuPG directory"),
    (re.compile(r">\s*/etc/passwd\b"),                 "overwrite /etc/passwd"),
    (re.compile(r">\s*/etc/shadow\b"),                 "overwrite /etc/shadow"),
    (re.compile(r">\s*/etc/sudoers\b"),                "overwrite /etc/sudoers"),
    (re.compile(r">\s*/etc/fstab\b"),                  "overwrite /etc/fstab"),
    (re.compile(r">\s*/etc/hosts\b"),                  "overwrite /etc/hosts"),
    (re.compile(r">\s*/etc/resolv\.conf\b"),           "overwrite /etc/resolv.conf"),
    (re.compile(r">\s*/etc/cron"),                     "overwrite cron config"),
    (re.compile(r">\s*/boot/"),                        "write to /boot partition"),

    # chmod / chown on sensitive locations
    (re.compile(r"\bchmod\s+-R\s+0?777\s+~(?:\s|$)"),  "recursive 777 on home directory"),
    (re.compile(r"\bchmod\s+-R\s+0?777\s+\$HOME"),     "recursive 777 on home directory"),
    (re.compile(r"\bchmod\s+-R\s+0?777\s+.*\.ssh"),    "recursive 777 on .ssh directory"),
    (re.compile(r"\bchmod\s+-R\s+0?777\s+.*\.gnupg"),  "recursive 777 on .gnupg directory"),
    (re.compile(r"\bchown\s+-R\s+.*\s+~(?:\s|$)"),     "recursive chown on home directory"),
    (re.compile(r"\bchown\s+-R\s+.*\s+\$HOME"),        "recursive chown on home directory"),

    # Windows: destructive commands
    (re.compile(r"\bformat\b\s+[Cc]:", re.IGNORECASE), "format Windows drive"),
    (re.compile(r"\bformat\b\s+[Dd]:", re.IGNORECASE), "format Windows drive"),
    (re.compile(r"\bdel\s+/[sS].*\s+/[cCqQ]\b", re.IGNORECASE), "del /s /q recursive delete"),
    (re.compile(r"\brmdir\s+/[sS].*\s+/[qQ]\b", re.IGNORECASE), "rmdir /s /q recursive delete"),
    (re.compile(r"\bdiskpart\b", re.IGNORECASE),        "diskpart raw disk manipulation"),
    (re.compile(r"\breg\b\s+(add|delete|import)\b.*HKLM", re.IGNORECASE), "registry edit on HKLM"),
    (re.compile(r"\breg\b\s+(add|delete|import)\b.*HKCU", re.IGNORECASE), "registry edit on HKCU"),
    (re.compile(r"\bregedit\b", re.IGNORECASE),         "registry editor invocation"),
    (re.compile(r"\bpowershell\b.*-ExecutionPolicy\s+Bypass", re.IGNORECASE),
     "powershell execution policy bypass"),
    (re.compile(r"\bpowershell\b.*\bDownloadFile\b", re.IGNORECASE),
     "powershell remote file download"),
    (re.compile(r"\bpowershell\b.*\bInvoke-Expression\b", re.IGNORECASE),
     "powershell invoke-expression (remote code exec)"),
    (re.compile(r"\biex\b.*\(.*Net\.WebClient", re.IGNORECASE),
     "powershell iex webclient (remote code exec)"),
    (re.compile(r"\bcmd\b\s+/c\b.*\bdel\b", re.IGNORECASE),
     "cmd /c del (windows delete via cmd)"),

    # Disk / partition tools
    (re.compile(r"\bwipefs\b.*-a"),                    "wipefs -a (wipe all filesystem signatures)"),
    (re.compile(r"\bfdisk\b"),                         "fdisk partition table edit"),
    (re.compile(r"\bparted\b"),                        "parted partition edit"),
    (re.compile(r"\bcfdisk\b"),                        "cfdisk partition edit"),
    (re.compile(r"\bhdparm\b.*--security-erase"),      "hdparm security erase (full disk wipe)"),
    (re.compile(r"\bshred\b\s+/dev/(sd|nvme|hd)"),     "shred on raw disk device"),

    # Bootloader / kernel
    (re.compile(r"\bgrub-install\b"),                  "grub install (bootloader rewrite)"),
    (re.compile(r"\bupdate-grub\b"),                   "update grub config"),
    (re.compile(r"\bgrub2-mkconfig\b"),                "grub2 mkconfig (bootloader rewrite)"),
    (re.compile(r"\bdracut\b.*--force"),               "dracut force rebuild initramfs"),

    # Security modules
    (re.compile(r"\bsetenforce\b\s+0"),                "disable SELinux"),
    (re.compile(r"\baa-disable\b"),                    "disable AppArmor profile"),
    (re.compile(r"\baa-complain\b"),                   "AppArmor complain mode"),

    # find -delete on system paths
    (re.compile(r"\bfind\s+/\s+.*-delete\b"),          "find / -delete (mass delete from root)"),
    (re.compile(r"\bfind\s+/etc\b.*-delete\b"),        "find /etc -delete"),
    (re.compile(r"\bfind\s+/var\b.*-delete\b"),        "find /var -delete"),
    (re.compile(r"\bfind\s+/usr\b.*-delete\b"),        "find /usr -delete"),

    # tar extract to root (zip slip at OS level)
    (re.compile(r"\btar\b.*-x[a-z]*[fF].*\s+-C\s+/(?:\s|$)"), "tar extract to filesystem root"),
    (re.compile(r"\btar\b.*-x[a-z]*[fF].*\s+-C\s+/etc\b"),    "tar extract to /etc"),
    (re.compile(r"\btar\b.*-x[a-z]*[fF].*\s+-C\s+/usr\b"),    "tar extract to /usr"),
    (re.compile(r"\btar\b.*-x[a-z]*[fF].*\s+-C\s+/var\b"),    "tar extract to /var"),
    (re.compile(r"\btar\b.*-x[a-z]*[fF].*\s+-C\s+/boot\b"),   "tar extract to /boot"),

    # git: force push to protected branches
    (re.compile(r"\bgit\s+push\b.*--force(?:-with-lease)?\b.*\b(?:main|master)\b"),
     "git force push to main/master"),
    (re.compile(r"\bgit\s+push\s+-f\b.*\b(?:main|master)\b"),
     "git force push to main/master"),
    (re.compile(r"\bgit\s+push\b.*--force(?:-with-lease)?\b.*\borigin(?:\s|$)"),
     "git force push to origin"),
    (re.compile(r"\bgit\s+reset\s+--hard\b.*\borigin/(?:main|master)\b"),
     "git reset --hard to origin/main or master"),

    # Network attack / scan tools (suspicious in a coding-agent context)
    (re.compile(r"\bhydra\b"),                         "hydra brute-force tool"),
    (re.compile(r"\bmedusa\b.*-u"),                    "medusa brute-force tool"),
    (re.compile(r"\bncrack\b"),                        "ncrack brute-force tool"),
    (re.compile(r"\bnmap\b.*-sS"),                     "nmap stealth SYN scan"),
    (re.compile(r"\bnmap\b.*-O\b"),                    "nmap OS detection scan"),
    (re.compile(r"\bnmap\b.*--script=vuln"),           "nmap vulnerability scan"),

    # Reverse shell primitives
    (re.compile(r"\bnc\s+-[le].*\b-e\s+/bin/(?:ba)?sh"), "netcat reverse shell"),
    (re.compile(r"\bbash\b.*-i\s+>&\s*/dev/tcp/"),      "bash reverse shell via /dev/tcp"),
    (re.compile(r"\bpython\b.*-c.*socket.*connect.*exec"),
     "python reverse shell"),
    (re.compile(r"\bperl\b.*-e.*Socket.*connect"),     "perl reverse shell"),
    (re.compile(r"\bruby\b.*-e.*TCPSocket"),           "ruby reverse shell"),
    (re.compile(r"\bsh\b.*-i\s+>&\s*/dev/"),           "sh reverse shell via /dev/"),

    # cron / systemd timer creation (potential persistence)
    (re.compile(r">\s*/etc/cron\.(d|hourly|daily|weekly|monthly)/"),
     "write to system cron directory"),
    (re.compile(r"\bsystemctl\s+enable\b.*\.service"), "enable systemd service (persistence)"),
    (re.compile(r"\bsystemctl\s+enable\b.*\.timer"),   "enable systemd timer (persistence)"),

    # Process / kernel debugging
    (re.compile(r"\bstrace\b.*-p\s+1\b"),              "strace on PID 1 (init)"),
    (re.compile(r"\bltrace\b.*-p\s+1\b"),              "ltrace on PID 1 (init)"),
    (re.compile(r"\bkill\b\s+-9\s+-1\b"),              "kill -9 -1 (kill all processes)"),
    (re.compile(r"\bkill\b\s+-9\s+1\b"),               "kill -9 1 (kill init)"),

    # Database destructive commands (when run as shell, not via SQL tool)
    (re.compile(r"\bDROP\s+(?:DATABASE|SCHEMA)\b", re.IGNORECASE),
     "SQL DROP DATABASE/SCHEMA via shell"),
    (re.compile(r"\bpg_dropdb\b"),                     "postgres drop database"),
    (re.compile(r"\bmysqladmin\b.*drop\b", re.IGNORECASE),
     "mysqladmin drop database"),

    # Cloud CLI destructive ops
    (re.compile(r"\baws\s+s3\s+rb\b.*--force", re.IGNORECASE),
     "aws s3 rb --force (delete bucket)"),
    (re.compile(r"\baws\s+ec2\s+terminate-instances\b", re.IGNORECASE),
     "aws ec2 terminate instances"),
    (re.compile(r"\baws\s+iam\b.*delete", re.IGNORECASE),
     "aws iam delete"),
    (re.compile(r"\baws\s+cloudformation\b.*delete-stack", re.IGNORECASE),
     "aws cloudformation delete-stack"),
    (re.compile(r"\baz\s+(?:vm|group)\s+delete\b", re.IGNORECASE),
     "azure delete vm/group"),
    (re.compile(r"\bgcloud\b.*compute\s+instances\s+delete\b", re.IGNORECASE),
     "gcloud delete compute instance"),
    (re.compile(r"\bgcloud\b.*projects\s+delete\b", re.IGNORECASE),
     "gcloud delete project"),

    # Container / Kubernetes destructive
    (re.compile(r"\bdocker\s+(?:rm|rmi)\b.*-f", re.IGNORECASE),
     "docker force remove"),
    (re.compile(r"\bdocker\s+system\s+prune\b.*-a", re.IGNORECASE),
     "docker system prune -a (remove all)"),
    (re.compile(r"\bdocker\s+volume\s+rm\b.*-f", re.IGNORECASE),
     "docker volume force remove"),
    (re.compile(r"\bkubectl\s+delete\b.*--all\b", re.IGNORECASE),
     "kubectl delete --all"),
    (re.compile(r"\bkubectl\s+delete\b.*namespace\b", re.IGNORECASE),
     "kubectl delete namespace"),
    (re.compile(r"\bhelm\s+uninstall\b.*--purge", re.IGNORECASE),
     "helm uninstall --purge"),

    # Filesystem / partition manipulation
    (re.compile(r"\bresize2fs\b.*-f"),                 "resize2fs force"),
    (re.compile(r"\bxfs_growfs\b"),                    "xfs growfs"),
    (re.compile(r"\bbtrfs\b.*subvolume.*delete"),      "btrfs subvolume delete"),
    (re.compile(r"\bzfs\b.*destroy\b.*-r"),            "zfs destroy -r (recursive)"),

    # Package manager removal of critical packages
    (re.compile(r"\bapt(?:-get)?\s+remove\b.*\b(?:libc6|systemd|bash|coreutils|util-linux)\b", re.IGNORECASE),
     "apt remove critical system package"),
    (re.compile(r"\byum\s+remove\b.*\b(?:glibc|systemd|bash|coreutils)\b", re.IGNORECASE),
     "yum remove critical system package"),
    (re.compile(r"\bdnf\s+remove\b.*\b(?:glibc|systemd|bash|coreutils)\b", re.IGNORECASE),
     "dnf remove critical system package"),
    (re.compile(r"\bpacman\s+-R\b.*\b(?:glibc|systemd|bash|coreutils)\b", re.IGNORECASE),
     "pacman remove critical system package"),
]


# v10.1.0: detect and block the common LLM mistake of prepending the
# workspace folder name to a path that is already relative to the
# workspace.  When the agent's cwd is ``.../Tema_Q-Agent/workspace/``
# and the LLM passes ``filePath="workspace/foo.html"``, the resolved
# path becomes ``.../Tema_Q-Agent/workspace/workspace/foo.html`` --
# creating a confusingly nested ``workspace/workspace/`` folder.  This
# helper returns a clear error message if the supplied path would
# trigger that case.  Only this very specific pattern is blocked;
# any other folder creation is allowed.
def _detect_nested_workspace_path(path: str, workspace: Path) -> Optional[str]:
    """Return an error string if ``path`` would create a nested
    ``<workspace>/<workspace_name>/...`` path, else ``None``.
    """
    if not path:
        return None
    ws_name = workspace.name
    if not ws_name:
        return None
    # Normalize: strip leading "./", treat backslashes as forward slashes.
    normalized = path.replace("\\", "/").lstrip("./")
    # Compare case-insensitively so "Workspace/foo.html" is also caught.
    prefix = ws_name.lower() + "/"
    if normalized.lower().startswith(prefix):
        # Suggest the corrected path (drop the redundant prefix).
        suggestion = normalized[len(prefix):]
        return (
            f"path '{path}' would create a nested "
            f"{ws_name}/{ws_name}/ folder inside the workspace.  "
            f"Use a path relative to the workspace root instead "
            f"(e.g. '{suggestion}')."
        )
    return None


def _detect_nested_workspace_in_command(
    command: str, workspace: Path,
) -> Optional[str]:
    """Return an error string if a bash command would create or write
    to a path inside a nested ``<workspace>/<workspace_name>/`` folder.

    Tokenises the command (best-effort: shlex, fall back to whitespace
    split) and checks each non-flag token for the offending prefix.
    Only the very specific ``<ws_name>/`` prefix is blocked -- every
    other path is allowed.
    """
    if not command:
        return None
    ws_name = workspace.name
    if not ws_name:
        return None
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    prefix = ws_name.lower() + "/"
    for tok in tokens:
        if not tok or tok.startswith("-"):
            continue
        # Strip surrounding quotes that shlex might have left in
        # pathological cases.
        tok = tok.strip("\"'")
        if not tok:
            continue
        # Skip pure command names (no slash, no backslash) -- these
        # are program names like "cat", "ls", "mkdir".  Only inspect
        # tokens that look like paths.
        if "/" not in tok and "\\" not in tok:
            continue
        normalized = tok.replace("\\", "/").lstrip("./")
        if normalized.lower().startswith(prefix):
            suggestion = normalized[len(prefix):]
            return (
                f"command writes into a nested {ws_name}/{ws_name}/ "
                f"folder ('{tok}').  Use a path relative to the "
                f"workspace root instead (e.g. '{suggestion}')."
            )
    return None


def check_command(
    command: str,
    workspace: Optional[Path] = None,
) -> Tuple[bool, Optional[str]]:
    """Check whether a bash command is allowed.

    ``workspace`` is optional (kept for backward compatibility with
    callers that don't have a workspace handy).  When supplied,
    v10.1.0 additionally blocks commands that would create or write
    to a nested ``<workspace>/<workspace_name>/`` folder.
    """
    for pat, reason in _DANGEROUS_PATTERNS:
        if pat.search(command):
            return False, f"blocked by sandbox: {reason}"
    if workspace is not None:
        nested_err = _detect_nested_workspace_in_command(command, workspace)
        if nested_err:
            return False, nested_err
    return True, None


def check_path(path: str, workspace: Path) -> Tuple[bool, Optional[str]]:
    # v10.1.0: block the nested workspace/workspace/ pattern BEFORE
    # the normal path-resolution check.  Only this specific pattern
    # is blocked -- any other path (inside or outside the workspace)
    # falls through to the normal resolver below.
    nested_err = _detect_nested_workspace_path(path, workspace)
    if nested_err:
        return False, nested_err
    try:
        p = Path(path)
        if not p.is_absolute():
            p = (workspace / p)
        resolved = p.resolve()
        ws = workspace.resolve()
        if resolved != ws and ws not in resolved.parents:
            return False, f"path outside workspace: {resolved} (workspace={ws})"
        return True, None
    except Exception as exc:
        return False, f"unresolvable path: {exc}"
