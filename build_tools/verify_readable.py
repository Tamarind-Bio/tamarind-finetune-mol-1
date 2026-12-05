"""Build-time check that the baked reference data is readable by an UNPRIVILEGED uid.

The build runs as root, so `test -s` and `mol doctor` pass on data only root can read. The job does not: the
EKS cluster runs the pod as uid 1000 (no `/etc/passwd` entry, not in the files' group), and an unreadable
`common/components.cif` surfaces far from its cause -- upstream's data prep swallows the PermissionError,
writes an empty index and the run then reports that the user's structures failed Mol-1's training filters.

"Readable by any other uid" means the world bit on the file AND the execute bit on every directory above it.

    python verify_readable.py PATH [PATH ...]
"""

import os
import stat
import sys


def offenders(path: str) -> list[str]:
    """Each component of `path` an unprivileged uid cannot get past, with its mode."""
    missing = []
    parts = os.path.abspath(path).split(os.sep)
    for i in range(1, len(parts)):
        current = os.sep + os.path.join(*parts[1:i + 1])
        mode = os.stat(current).st_mode
        needed = stat.S_IXOTH if os.path.isdir(current) else stat.S_IROTH
        if not mode & needed:
            missing.append(f"{current} (mode {stat.filemode(mode)}, needs {'o+x' if os.path.isdir(current) else 'o+r'})")
    return missing


def main(paths: list[str]) -> int:
    bad = []
    for path in paths:
        if not os.path.exists(path):
            bad.append(f"{path}: does not exist")
            continue
        bad += offenders(path)
    for line in bad:
        print(f"NOT READABLE BY AN UNPRIVILEGED UID: {line}", file=sys.stderr)
    if bad:
        print("The job runs as uid 1000; chmod -R a+rX the data in the layer that writes it.", file=sys.stderr)
        return 1
    print(f"readable by any uid: {', '.join(paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
