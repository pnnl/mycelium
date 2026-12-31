"""Read the task's restricted host-side strace log into a release-capture receipt.

The host follows descendants. The sandbox makes every declared byte a
potential exposure and permits only TCP Internet sockets. Any Internet socket
marks remote scientific exposure unknown, including incomplete connection
observations. Start with observe_trace.
"""

import re

PID = re.compile(r'^\s*(\d+)\s+(.*)$')
CALL = re.compile(r'([a-z0-9_]+)\(')
RESUME = re.compile(r'<\.\.\. ([a-z0-9_]+) resumed>')
EXIT = re.compile(r'\+\+\+ (?:exited with \d+|killed by .*) \+\+\+$')
OPEN_INPUT = re.compile(r'= \d+</inputs/(?P<name>[A-Za-z0-9_.-]+)>$')
PORT = re.compile(r'sin6?_port=htons\((\d+)\)')
ADDRESS = re.compile(r'(?:inet_addr\("([^"]+)"\)|inet_pton\(AF_INET6, "([^"]+)")')
FORKED = re.compile(r'= (\d+)(?:<[^>]*>)?$')
PROCESS_CALLS = {'clone', 'clone3', 'fork', 'vfork'}
TRACED = PROCESS_CALLS | {'execve', 'execveat', 'open', 'openat', 'openat2', 'connect', 'socket'}


def _destination(pid, line):
    port, address = PORT.search(line), ADDRESS.search(line)
    status = 'unresolved'
    if line.endswith('= 0'):
        status = 'connected'
    elif '= -1 EINPROGRESS' in line:
        status = 'in_progress'
    elif '= -1 ' in line:
        status = 'failed'
    return dict(
        pid=int(pid),
        address=(address[1] or address[2]) if address else None,
        port=int(port[1]) if port else None,
        status=status,
    )


def observe_trace(trace, inputs):
    """Accept only fully paired calls and terminal evidence for every observed process and child."""
    observed, exited, opened = set(), set(), set()
    pending, connections = {}, []
    continuous, entered, remote = True, False, False
    for record in trace:
        match = PID.fullmatch(record.rstrip())
        if not match:
            continuous = False
            continue
        pid, line = match.groups()
        if pid in exited:
            continuous = False
        observed.add(pid)
        if EXIT.fullmatch(line):
            exited.add(pid)
            continue
        if line.startswith('--- SIG') and line.endswith(' ---'):
            continue
        resume = RESUME.match(line)
        if resume:
            previous = pending.pop(pid, None)
            if not previous or previous[0] != resume[1]:
                continuous = False
                continue
            line = previous[1] + line[resume.end() :]
        call = CALL.match(line)
        if not call or call[1] not in TRACED or pid in pending:
            continuous = False
            continue
        name = call[1]
        if line.endswith('<unfinished ...>'):
            pending[pid] = (name, line.removesuffix('<unfinished ...>'))
            continue
        if ' = ' not in line or re.search(r' = \?(?:\s|$)', line):
            continuous = False
        if name in PROCESS_CALLS:
            child = FORKED.search(line)
            if child and int(child[1]) > 0:
                observed.add(child[1])
        elif name == 'execve' and line.startswith('execve("/usr/bin/python3",') and line.endswith('= 0'):
            entered = True
        elif name in {'open', 'openat', 'openat2'}:
            grant = OPEN_INPUT.search(line)
            if grant and grant['name'] in inputs:
                opened.add(inputs[grant['name']])
        elif name == 'socket':
            remote |= 'AF_INET' in line or (entered and 'AF_UNIX' not in line and 'AF_NETLINK' not in line)
        elif name == 'connect' and (entered or 'AF_INET' in line):
            if 'sa_family=AF_UNIX' in line and '= -1 ' in line and '= -1 EINPROGRESS' not in line:
                continue
            remote = True
            if len(connections) < 256:
                connections.append(_destination(pid, line))
            else:
                continuous = False
    complete = bool(entered and continuous and not pending and observed == exited)
    return dict(
        opened_inputs=sorted(opened),
        outbound=connections,
        remote_input_unknown=remote or not complete,
        observer_complete=complete,
    )
