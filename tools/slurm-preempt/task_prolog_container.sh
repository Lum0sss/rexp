#!/bin/sh
# REXP-PREEMPT-HOOK
# Minimal POSIX no-op TaskProlog bind-mounted into Enroot/Pyxis containers
# at /usr/local/lib/rexp/task_prolog.sh via /etc/enroot/mounts.d/50-rexp-task-prolog.fstab.
# Prevents Slurm TaskProlog failures inside arbitrary container rootfs images
# (including minimal images without bash) and guarantees host LD_PRELOAD never enters containers.
exit 0
