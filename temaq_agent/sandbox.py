"""Sandbox filter -- the only thing between the agent and your filesystem."""
from __future__ import annotations

import re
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
]


def check_command(command: str) -> Tuple[bool, Optional[str]]:
    for pat, reason in _DANGEROUS_PATTERNS:
        if pat.search(command):
            return False, f"blocked by sandbox: {reason}"
    return True, None


def check_path(path: str, workspace: Path) -> Tuple[bool, Optional[str]]:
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
