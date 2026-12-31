"""Build the Linux seccomp filter for a confined scientific Python process.

Use libseccomp's native ABI table and deny other ABIs by default. Trial code
can open regular mounted files and create Internet TCP connections. Only
connect can set a remote destination. Unsupported system calls fail closed.
Start with trial_filter, which exports the compiled filter for bubblewrap.
"""
import ctypes as C
import errno
import os
from contextlib import contextmanager
import socket
import tempfile


# Usual CPython, dynamic linker, numerical libraries and subprocess operations.
# Namespace creation, ptrace, io_uring and alternate socket interfaces are absent.
ORDINARY = """
read write readv writev pread64 pwrite64 lseek close close_range fcntl dup dup2 dup3
open openat stat stat64 fstat fstat64 lstat lstat64 newfstatat statx statfs fstatfs
access faccessat faccessat2 readlink readlinkat getcwd chdir fchdir getdents getdents64
mkdir mkdirat unlink unlinkat rename renameat renameat2 link linkat symlink symlinkat
truncate ftruncate chmod fchmod fchmodat utimensat flock fsync fdatasync umask
mmap mmap2 mprotect munmap mremap madvise brk msync getrandom
clock_gettime clock_nanosleep gettimeofday nanosleep times getrusage
rt_sigaction rt_sigprocmask rt_sigreturn rt_sigtimedwait sigaltstack restart_syscall
getpid getppid gettid getuid geteuid getgid getegid getgroups getpgrp getpgid getsid
setpgid setsid wait4 waitid kill tgkill getrlimit prlimit64 sched_yield sched_getaffinity
futex futex_waitv set_tid_address set_robust_list rseq arch_prctl uname sysinfo
pipe pipe2 select pselect6 poll ppoll epoll_create1 epoll_ctl epoll_pwait epoll_wait
eventfd2 getitimer setitimer execve execveat fork vfork exit exit_group
connect recvfrom getsockname getpeername getsockopt setsockopt shutdown
""".split()

ALLOW = 0x7FFF0000
ERRNO = 0x00050000
EQ = 4
MASKED_EQ = 7


class Comparison(C.Structure):
    _fields_ = [("argument", C.c_uint), ("operator", C.c_uint), ("a", C.c_uint64), ("b", C.c_uint64)]


def _library():
    lib = C.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [C.c_uint32]
    lib.seccomp_init.restype = C.c_void_p
    lib.seccomp_release.argtypes = [C.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes = [C.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [C.c_void_p, C.c_uint32, C.c_int, C.c_uint, C.POINTER(Comparison)]
    lib.seccomp_export_bpf.argtypes = [C.c_void_p, C.c_int]
    return lib


@contextmanager
def trial_filter():
    """Yield an inherited filter descriptor only for bubblewrap's setup phase."""
    lib = _library()
    ctx = lib.seccomp_init(ERRNO | errno.EPERM)
    if not ctx:
        raise RuntimeError("seccomp_init_failed")

    def add(name, *checks, action=ALLOW):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0:  # syscall unavailable on this ABI
            return
        comparisons = (Comparison * len(checks))(*checks)
        if lib.seccomp_rule_add_array(ctx, action, number, len(checks), comparisons) != 0:
            raise RuntimeError("seccomp_rule_failed")

    try:
        for name in ORDINARY:
            add(name)
        # Some libcs use clone3 first. ENOSYS selects their audited clone fallback.
        add("clone3", action=ERRNO | errno.ENOSYS)
        # Descendants must stay in the same namespaces and in the host observer's trace.
        namespace_or_untraced = 0x7E020080 | 0x00800000
        add("clone", Comparison(0, MASKED_EQ, namespace_or_untraced, 0))
        for family in (socket.AF_INET, socket.AF_INET6):
            add("socket", Comparison(0, EQ, family, 0), Comparison(1, MASKED_EQ, 15, socket.SOCK_STREAM),
                Comparison(2, EQ, 0, 0))
            add("socket", Comparison(0, EQ, family, 0), Comparison(1, MASKED_EQ, 15, socket.SOCK_STREAM),
                Comparison(2, EQ, socket.IPPROTO_TCP, 0))
        # CPython uses FIONBIO to implement socket timeouts.
        add("ioctl", Comparison(1, EQ, 0x5421, 0))
        # send()/recv() on an already connected stream. No destination argument.
        add("sendto", Comparison(4, EQ, 0, 0))
        with tempfile.TemporaryFile() as output:
            if lib.seccomp_export_bpf(ctx, output.fileno()) != 0:
                raise RuntimeError("seccomp_export_failed")
            os.lseek(output.fileno(), 0, os.SEEK_SET)
            yield output.fileno()
    finally:
        lib.seccomp_release(ctx)
