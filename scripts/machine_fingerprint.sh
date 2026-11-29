#!/usr/bin/env bash
#
# Fingerprint of an experiment machine: everything that must be the same on every machine running the Apollo
# experiments (MATCH lines), and context worth knowing before a long run (INFO lines).
#
# Usage, from the repository root:
#   bash scripts/machine_fingerprint.sh > fingerprint_$(hostname).txt          # on every machine
#   bash scripts/machine_fingerprint.sh compare fingerprint_*.txt              # anywhere: the MATCH lines that differ
#
# MATCH: CPU model, sockets, cores, threads, frequency governor and boost, memory, swap, OS and kernel, Docker, the
# Apollo image, Apollo's build and map, DoppelTest's config.py settings, the converted map, EVITA's and FrenetiX's
# commits, both Python environments' packages. INFO: free disk, disk type, load, other users' processes, containers.

if [[ "${1:-}" == "compare" ]]; then
    shift
    if (( $# < 2 )); then
        echo "Usage: bash scripts/machine_fingerprint.sh compare <fingerprint1> <fingerprint2> [...]" >&2
        exit 2
    fi
    python3 - "$@" <<'EOF'
import sys
prints = {}
for path in sys.argv[1:]:
    values = {}
    for line in open(path):
        if line.startswith("MATCH "):
            key, _, value = line[6:].rstrip("\n").partition(" = ")
            values[key] = value
    prints[path] = values
keys = sorted({k for v in prints.values() for k in v})
differ = [k for k in keys if len({v.get(k, "<missing>") for v in prints.values()}) > 1]
print(f"{len(keys)} MATCH items compared across {len(prints)} machines: {len(differ)} differ")
for k in differ:
    print(f"\n  {k}")
    for path, values in prints.items():
        print(f"    {path}: {values.get(k, '<missing>')}")
sys.exit(1 if differ else 0)
EOF
    exit $?
fi

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repository_root"
match() { printf 'MATCH %s = %s\n' "$1" "$2"; }
info() { printf 'INFO  %s = %s\n' "$1" "$2"; }
value() { "$@" 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g; s/ $//'; }
or_unavailable() { local v; v="$("$@")"; echo "${v:-unavailable}"; }
governor() { cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c | tr -s ' ' | sed 's/^ //' | tr '\n' ' ' | sed 's/ $//'; }
boost() {
    if [[ -r /sys/devices/system/cpu/intel_pstate/no_turbo ]]; then
        [[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" == "1" ]] && echo "turbo off" || echo "turbo on"
    elif [[ -r /sys/devices/system/cpu/cpufreq/boost ]]; then
        [[ "$(cat /sys/devices/system/cpu/cpufreq/boost)" == "1" ]] && echo "boost on" || echo "boost off"
    fi
}
digest() { if [[ -e "$1" ]]; then md5sum "$1" 2>/dev/null | cut -c1-12; else echo "<missing>"; fi; }

info "host" "$(hostname)"
info "date" "$(date -Is)"

# ---------- Hardware and operating system ----------
match "os" "$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")"
match "kernel" "$(uname -r)"
match "cpu.model" "$(value sh -c "lscpu | sed -n 's/^Model name: *//p'")"
match "cpu.sockets" "$(value sh -c "lscpu | sed -n 's/^Socket(s): *//p'")"
match "cpu.cores_per_socket" "$(value sh -c "lscpu | sed -n 's/^Core(s) per socket: *//p'")"
match "cpu.threads_per_core" "$(value sh -c "lscpu | sed -n 's/^Thread(s) per core: *//p'")"
match "cpu.online" "$(nproc)"
match "cpu.max_mhz" "$(or_unavailable value sh -c "lscpu | sed -n 's/^CPU max MHz: *//p'")"
match "cpu.governor" "$(or_unavailable governor)"
match "cpu.boost" "$(or_unavailable boost)"
match "memory.total_gb" "$(awk '/MemTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)"
match "swap.total_gb" "$(awk '/SwapTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)"
info "disk.free_gb" "$(df -BG --output=avail "$repository_root" 2>/dev/null | tail -1 | tr -dc '0-9')"
info "disk.rotational" "$(value sh -c "lsblk -dno NAME,ROTA,TYPE | awk '\$3==\"disk\" {print \$1\":\"(\$2==1?\"hdd\":\"ssd\")}'")"

# ---------- Docker and Apollo ----------
match "docker.server" "$(docker version --format '{{.Server.Version}}' 2>/dev/null || echo unavailable)"
match "docker.cgroup" "$(docker info --format '{{.CgroupDriver}} v{{.CgroupVersion}}' 2>/dev/null || echo unavailable)"
info "docker.without_sudo" "$(docker ps >/dev/null 2>&1 && echo yes || echo NO)"
match "apollo.image" "$(docker images --no-trunc --format '{{.Repository}}:{{.Tag}} {{.ID}}' 2>/dev/null | grep 'apolloauto/apollo:dev' | head -1 || echo none)"
config_value() {
    (cd EVITA_DoppelTest && python3 -c "import config; print(getattr(config, '$1', '<missing>'))" 2>/dev/null) || echo "<unreadable>"
}
apollo_root="$(config_value APOLLO_ROOT)"
info "apollo.root" "$apollo_root"
match "apollo.map_dir" "$(sed -n 's/^--map_dir=//p' "$apollo_root/modules/common/data/global_flagfile.txt" 2>/dev/null | xargs -r basename || echo '<missing>')"
match "apollo.built" "$([[ -d "$apollo_root/bazel-bin/modules/planning" ]] && echo yes || echo NO)"
match "apollo.planning_conf" "$(digest "$apollo_root/modules/planning/conf/planning.conf")"
match "apollo.flagfile" "$(digest "$apollo_root/modules/common/data/global_flagfile.txt")"
info "apollo.files_owned_by_root" "$(find "$apollo_root/data" "$apollo_root/.cache" -maxdepth 2 -user root 2>/dev/null | wc -l)"
info "apollo.containers" "$(value sh -c "docker ps --format '{{.Names}}' | grep -c apollo_dev")"

# ---------- DoppelTest's settings and EVITA ----------
for name in MAX_ADC_COUNT SCENARIO_UPPER_LIMIT MAX_PD_COUNT RUN_FOR_HOUR USE_SIM_CONTROL_STANDALONE PERCEPTION_FREQUENCY; do
    match "config.$name" "$(config_value "$name")"
done
match "config.hd_map" "$(config_value HD_MAP_PATH | xargs -r dirname | xargs -r basename)"
map_name="$(config_value HD_MAP_PATH | xargs -r dirname | xargs -r basename)"
match "converted_map" "$(digest "EVITA_DoppelTest/data/converted_maps/$map_name/$map_name.xml")"
match "hd_map" "$(digest "EVITA_DoppelTest/data/maps/$map_name/base_map.bin")"
match "evita.commit" "$(git rev-parse --short HEAD 2>/dev/null || echo '<no git>')"
match "evita.uncommitted_files" "$(git status --porcelain 2>/dev/null | grep -v '^??' | wc -l)"
match "frenetix.commit" "$(git -C Frenetix-Motion-Planner rev-parse --short HEAD 2>/dev/null || echo '<no git>')"

# ---------- Python environments ----------
for env in .venv310 .venv38; do
    if [[ -x "$env/bin/python" ]]; then
        match "$env.python" "$("$env/bin/python" -c 'import sys; print(sys.version.split()[0])')"
        match "$env.packages" "$("$env/bin/python" -m pip freeze --exclude-editable 2>/dev/null | sort | md5sum | cut -c1-12)"
    else
        match "$env.python" "<missing>"
    fi
done

# ---------- Context before a long run ----------
info "load" "$(cut -d' ' -f1-3 /proc/loadavg)"
info "busiest_processes" "$(ps -eo user:12,pcpu,comm --sort=-pcpu --no-headers 2>/dev/null | head -5 | awk '{printf "%s:%s:%s%% ", $1, $3, $2}')"
info "logged_in_users" "$(who 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' ')"
