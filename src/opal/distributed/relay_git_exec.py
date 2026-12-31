"""Apply Linux file limits before replacing this subprocess with the fixed Git executable.

This small launcher uses only the standard library. Running it as a separate
interpreter keeps resource changes out of the research worker and avoids
pre-exec Python callbacks in a potentially multithreaded caller.
"""
import os
import resource
import sys


def main():
    requested = int(sys.argv[1])
    _, inherited = resource.getrlimit(resource.RLIMIT_FSIZE)
    maximum = requested if inherited == resource.RLIM_INFINITY else min(inherited, requested)
    resource.setrlimit(resource.RLIMIT_FSIZE, (maximum, maximum))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.execv('/usr/bin/git', ['/usr/bin/git', *sys.argv[2:]])


if __name__ == '__main__':
    main()
