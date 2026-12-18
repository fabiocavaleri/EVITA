"""
Infrastructure robustness for Apollo runs, shared by EVITA's pipeline and DoppelTest's baseline, so that both get the
same chances to start cleanly.
None of it changes a scenario, a search, or DoppelTest's code; it only changes how Apollo's containers are started, waited for, pinned and restarted.

- Fresh containers for every run (remove_containers): DoppelTest reuses a running container as it is, and after an
  earlier (above all an interrupted) run its Dreamview may refuse connections.
- Waiting for Dreamview (wait_for_dreamview): DoppelTest connects once, right after starting it; Apollo can take tens
  of seconds to be ready, more on a loaded machine.
- Readiness before a scenario's clock starts (ensure_ready): ApolloContainer.reset() restarts the modules, the bridge
  and the standalone sim control with `docker exec` calls that return before the processes are ready; a late sim control
  leaves a vehicle without localization. ensure_ready waits (up to EVITA_APOLLO_READINESS_TIMEOUT, 20 s) until every
  instance publishes localization; if some are ready and others are not, the late ones are re-initialized once. Planning
  cannot be checked: it is driven by prediction, which needs the perceived obstacles, and DoppelTest's message broker only
  publishes them once the scenario runs. The scenario always proceeds (the health check judges the run).
  EVITA_APOLLO_READINESS=0 skips the check.
- CPU pinning (pin_containers): each Apollo container on its own cores (APOLLO_CPUS), so that the instances' real-time
  planning (a 100 ms cycle) does not compete for the same cores.
- Apollo's logs with failed scenarios (copy_apollo_logs): the cause of a failure (e.g. "Failed to shrink route segment").

Why containers are also restarted after a failed attempt and every N scenarios (evita/executors/apollo_executor.py; the
restarts count against EVITA's time budget, as DoppelTest's wall-clock budget counts everything):
- DoppelTest's author reports Dreamview breaking after many socket communications, unsolved
  (https://github.com/YuqiHuai/SORA-SVL/issues/34);
- Apollo's planning can switch off in the middle of a sim-control run, stopping the simulation
  (https://github.com/ApolloAuto/apollo/issues/12940), and stay "Routing is not ready"
  (https://github.com/ApolloAuto/apollo/issues/14802);
- simulation-based ADS testing is flaky in general (Osikowicz, McMinn, Shin, FTW 2025: about 31% of benchmark scenarios
  potentially flaky in CARLA and MetaDrive; Amini, Naseri, Nejati, EMSE: flaky tests are discarded or limited).
"""
import os
import time
import subprocess
from typing import Callable, List, Sequence

# Seconds to wait for Dreamview to accept connections, and for every instance to publish localization and planning
DREAMVIEW_WAIT = float(os.environ.get("EVITA_APOLLO_DREAMVIEW_WAIT", 60))
READINESS_TIMEOUT = float(os.environ.get("EVITA_APOLLO_READINESS_TIMEOUT", 20))
READINESS_ENABLED = os.environ.get("EVITA_APOLLO_READINESS", "1") != "0"
# Apollo's modules that must run before a scenario's clock starts (substrings of their command lines: Apollo 7 runs each
# as `mainboard -d .../<module>.dag`): a routing request reaching an instance whose routing module is not running is lost
# (DoppelTest sends it once), and the vehicle stays "routing not ready" (Apollo issue 14802)
MODULE_PATTERNS = [p for p in os.environ.get("EVITA_APOLLO_MODULES", "routing.dag,planning.dag").split(",") if p]
POLL_SECONDS = 0.5
# Lines kept from the end of each Apollo log file
LOG_TAIL_LINES = 300

def container_names(count: int) -> List[str]:
    """
    Apollo's containers, as DoppelTest names them (ApolloContainer(APOLLO_ROOT, f"ROUTE_{k}") -> apollo_dev_ROUTE_k)
    """
    return [f"apollo_dev_ROUTE_{k}" for k in range(count)]

def remove_containers(count: int, log: Callable[[str], None] = print) -> None:
    """
    Remove the containers left by an earlier run, so that the next start creates fresh ones (dev_start.sh)
    """
    names = container_names(count)

    log(f"Removing Apollo's containers left by earlier runs ({names[0]} ... {names[-1]})")
    try:
        subprocess.run(["docker", "rm", "-f", *names], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL, check = False)
    except FileNotFoundError:
        log("Warning: docker not found: Apollo's containers not removed")

# ---------- CPU pinning ----------

def parse_cpu_list(text: str) -> List[int]:
    """
    Cores of a CPU list as taskset writes it ("0-3,8,10-11"); ValueError if malformed
    """
    cpus = []

    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
    
        if "-" in part:
            first, last = (int(x) for x in part.split("-", 1))
    
            if last < first:
                raise ValueError(f"invalid CPU range {part}")
    
            cpus.extend(range(first, last + 1))
        else:
            cpus.append(int(part))
    
    if not cpus or any(c < 0 for c in cpus):
        raise ValueError(f"invalid CPU list {text!r}")
    
    return sorted(set(cpus))

def split_cpus(cpus: Sequence[int], count: int) -> List[List[int]]:
    """
    One share of the cores per container: contiguous, as equal as possible (the first shares get the extra cores);
    with fewer cores than containers, containers share cores round-robin
    """
    cpus = list(cpus)

    if len(cpus) < count:
        return [[cpus[k % len(cpus)]] for k in range(count)]
    
    size, extra = divmod(len(cpus), count)
    shares, start = [], 0
    
    for k in range(count):
        end = start + size + (1 if k < extra else 0)
        shares.append(cpus[start:end])
        start = end
    
    return shares

def cpuset(cores: Sequence[int]) -> str:
    return ",".join(str(c) for c in cores)

def pin_containers(cpu_text: str, count: int, log: Callable[[str], None] = print, names: Sequence[str] = None) -> dict:
    """
    Pin each Apollo container to its share of the cores in cpu_text (docker update --cpuset-cpus); {container: cores}
    """
    if not cpu_text:
        return {}
    
    shares = split_cpus(parse_cpu_list(cpu_text), count)
    
    if len(parse_cpu_list(cpu_text)) < count:
        log(f"Warning: APOLLO_CPUS has fewer cores ({cpu_text}) than Apollo containers ({count}): containers share cores")

    pinned = {}
    for name, cores in zip(names or container_names(count), shares):
        try:
            subprocess.run(["docker", "update", "--cpuset-cpus", cpuset(cores), name], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL, check = False)
            pinned[name] = cpuset(cores)
        except FileNotFoundError:
            log("Warning: docker not found: Apollo's containers not pinned")
            return {}
    
    log("Apollo's containers pinned: " + ", ".join(f"{name} -> {cores}" for name, cores in pinned.items()))
    
    return pinned

def pin_container(cpu_text: str, count: int, name: str, log: Callable[[str], None] = print) -> None:
    """
    Pin one container (apollo_dev_ROUTE_k) to its share of the cores (for containers created one at a time)
    """
    if not cpu_text:
        return
    
    index = int(name.rsplit("_", 1)[-1])
    cores = split_cpus(parse_cpu_list(cpu_text), count)[index]
    
    try:
        subprocess.run(["docker", "update", "--cpuset-cpus", cpuset(cores), name], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL, check = False)
        log(f"Apollo's container pinned: {name} -> {cpuset(cores)}")
    except FileNotFoundError:
        log("Warning: docker not found: Apollo's container not pinned")

# ---------- Dreamview ----------

def _websocket_errors() -> tuple:
    """
    The websocket client's errors (a failed handshake, such as HTTP 404 while Dreamview starts), if the client is installed
    """
    try:
        from websocket import WebSocketException
        return (WebSocketException,)
    except ImportError:
        return ()


def wait_for_dreamview(dreamview_class, timeout: float = None, poll: float = 2.0) -> None:
    """
    Make Dreamview's connection wait until Dreamview accepts it (up to timeout seconds) instead of failing at once: a refused
    connection or a failed websocket handshake (Dreamview's web server up before its websocket) is retried
    """
    if getattr(dreamview_class.__init__, "_waits_for_dreamview", False):
        return
    
    original = dreamview_class.__init__

    def __init__(self, *args, **kwargs):
        deadline = time.time() + (DREAMVIEW_WAIT if timeout is None else timeout)

        while True:
            try:
                return original(self, *args, **kwargs)
            except (OSError,) + _websocket_errors():
                # Refused while Dreamview starts, or answered without its websocket yet (e.g. HTTP 404 from its web
                # server): wait; a port held by another program keeps failing and raises after the timeout
                if time.time() >= deadline:
                    raise
                time.sleep(poll)

    __init__._waits_for_dreamview = True
    dreamview_class.__init__ = __init__

# ---------- Readiness ----------

def is_ready(runner) -> bool:
    """
    An Apollo instance is ready when it publishes localization (its sim control runs). Planning cannot be checked before
    the scenario: it needs prediction, which needs the obstacles DoppelTest's message broker publishes once it runs.
    """
    return getattr(runner, "localization", None) is not None

def wait_until_ready(runners, timeout: float = None, poll: float = POLL_SECONDS) -> list:
    """
    Wait until every runner is ready, up to timeout seconds; the runners still not ready
    """
    deadline = time.time() + (READINESS_TIMEOUT if timeout is None else timeout)

    while True:
        late = [runner for runner in runners if not is_ready(runner)]
    
        if not late or time.time() >= deadline:
            return late
    
        time.sleep(poll)

def container_ids(names: Sequence[str]) -> dict:
    """
    {container name: full container id} (one docker inspect for all); {} if docker cannot tell
    """
    try:
        result = subprocess.run(["docker", "inspect", "-f", "{{.Name}} {{.Id}}", *names], stdout = subprocess.PIPE,
                                stderr = subprocess.DEVNULL, text = True, timeout = 20)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {}
    ids = {}
    for line in result.stdout.splitlines():
        name, _, cid = line.strip().partition(" ")
        if cid:
            ids[name.lstrip("/")] = cid
    return ids


def running_modules(ids: dict, patterns: Sequence[str], proc: str = "/proc") -> dict:
    """
    {container name: the patterns found in the command lines of its processes}, from the host's process table (a
    container's processes carry its id in their cgroup): no docker exec, milliseconds
    """
    found = {name: set() for name in ids}
    for pid in os.listdir(proc):
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join(proc, pid, "cgroup")) as f:
                cgroup = f.read()
            owner = next((name for name, cid in ids.items() if cid in cgroup), None)
            if owner is None:
                continue
            with open(os.path.join(proc, pid, "cmdline"), "rb") as f:
                command = f.read().replace(b"\0", b" ").decode(errors = "replace")
        except OSError:
            continue
        found[owner].update(p for p in patterns if p in command)
    return found


def wait_for_modules(runners, timeout: float = None, log: Callable[[str], None] = print, poll: float = POLL_SECONDS,
                     proc: str = "/proc") -> list:
    """
    Wait until every instance's modules (MODULE_PATTERNS) run; the runners still missing one at the end. If no process
    matches in any container during the whole wait, the patterns may not fit this Apollo: logged, and nothing waits.
    """
    names = [_name(r) for r in runners]
    ids = container_ids(names)
    if not ids or not MODULE_PATTERNS:
        return []
    deadline = time.time() + (READINESS_TIMEOUT if timeout is None else timeout)
    seen_any = False
    while True:
        found = running_modules(ids, MODULE_PATTERNS, proc)
        seen_any = seen_any or any(found.values())
        late = [r for r in runners if set(MODULE_PATTERNS) - found.get(_name(r), set())]
        if not late:
            return []
        if time.time() >= deadline:
            if not seen_any:
                log("Module check: no process matched " + ", ".join(MODULE_PATTERNS) + " in any container (EVITA_APOLLO_MODULES may not fit this Apollo)")
                return []
            log("Apollo modules not running before the scenario (it proceeds): " + ", ".join(
                f"{_name(r)} without {', '.join(sorted(set(MODULE_PATTERNS) - found.get(_name(r), set())))}" for r in late))
            return late
        time.sleep(poll)


def reinitialize(runner, log: Callable[[str], None] = print, attempts: int = 2, pause: float = 2.0) -> bool:
    """
    Re-initialize a late instance (DoppelTest's ApolloRunner.initialize). Its bridge may not be back yet right after the
    container's reset (a broken pipe or a refused connection): retried once after a pause; if it still fails, logged and
    left as it is. This step is ours, so it must never end the caller's run: the scenario proceeds, and the health check
    judges it. Whether the re-initialization succeeded.
    """
    for attempt in range(1, attempts + 1):
        try:
            runner.initialize()
            return True
        except Exception as exc:                      # BrokenPipeError, ConnectionError, socket errors, ...
            if attempt < attempts:
                time.sleep(pause)
            else:
                log(f"Re-initializing {_name(runner)} failed ({type(exc).__name__}: {exc}); the scenario proceeds")
    return False


def ensure_ready(runners, timeout: float = None, log: Callable[[str], None] = print, poll: float = POLL_SECONDS) -> list:
    """
    Wait until every instance publishes localization. If some are ready and others are not, the late ones are
    re-initialized once (ApolloRunner.initialize) and waited for again; if none is ready, nothing is re-initialized (a
    systematic absence, not a late instance). The runners still not ready at the end; the caller proceeds either way.
    """
    if not READINESS_ENABLED or not runners:
        return []
    late = wait_until_ready(runners, timeout, poll)
    if late and len(late) < len(runners):
        log("Apollo instances without localization after %.0f s, re-initializing: %s" % (READINESS_TIMEOUT if timeout is None else timeout, ", ".join(_name(r) for r in late)))
        for runner in late:
            # DoppelTest's re-initialization closes the old bridge connection but never stops its reading thread, which
            # then loops on the closed socket forever (a non-daemon thread: the process could never exit) and burns a core.
            # Clearing its flag ends the loop once the socket is closed (not bridge.stop(): its join could block on a socket
            # that receives nothing)
            bridge = getattr(getattr(runner, "container", None), "bridge", None)
            if bridge is not None and hasattr(bridge, "spinning"):
                bridge.spinning = False
            reinitialize(runner, log)
        late = wait_until_ready(runners, timeout, poll)
    if late:
        log("Apollo instances without localization before the scenario (it proceeds): " + ", ".join(_name(r) for r in late))
    # Then Apollo's routing and planning modules running (the first routing request is sent at the clock's start, once)
    late_modules = wait_for_modules(runners, timeout, log, poll)
    return late + [r for r in late_modules if r not in late]


def _name(runner) -> str:
    container = getattr(runner, "container", None)

    return getattr(container, "container_name", str(runner))

# ---------- Logs ----------

def copy_apollo_logs(apollo_root: str, target: str, lines: int = LOG_TAIL_LINES) -> int:
    """
    The last lines of every Apollo log file (APOLLO_ROOT/data/log, shared by the containers; DoppelTest clears it at
    every scenario's start, so these are the scenario's) into target; the number of files copied
    """
    log_dir = os.path.join(apollo_root, "data", "log")

    if not os.path.isdir(log_dir):
        return 0
    
    os.makedirs(target, exist_ok = True)
    copied = 0
    
    for name in sorted(os.listdir(log_dir)):
        path = os.path.join(log_dir, name)
    
        if not os.path.isfile(path) or os.path.islink(path):
            continue
        try:
            with open(path, "rb") as f:
                tail = f.readlines()[-lines:]
            with open(os.path.join(target, name + ".tail.txt"), "wb") as f:
                f.writelines(tail)
            copied += 1
        except OSError:
            continue
    
    return copied