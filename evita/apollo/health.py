"""
Health check of an Apollo execution: verify whether Apollo ran the scenario as specified, so that its evaluation can be used.

An execution is unhealthy when a vehicle:
- did not run: no localization (its Apollo instance did not start);
- never moved (localized, but never left its start; FrenetiX's rule for agents that do not start);
- lost its planning: no plan at all for at least PLANNING_STOPPED_LIMIT seconds or more of its run, without having
  completed its mission.
  A localized vehicle without any plan has lost its planning too.

A collision ends a vehicle's evaluation, so what happens after its first collision does not count.
"""
from typing import List

from .trace import TraceConversion

# Seconds without any plan at the end of a vehicle's run, without its mission completed, that mean its planner died.
PLANNING_STOPPED_LIMIT = 5.0

# A planner that does not work: no plan, or at least this share of its plans "not ready" or with a planning error
FAILING_PLANNER_SHARE = 0.5
# Marks a problem of Apollo's own behaviour (a vehicle waiting the whole scenario, e.g. at a red light): the scenario is
# non-interesting, and retrying it would only repeat it
NON_INTERESTING = "non-interesting"


def planner_working(main_decisions) -> bool:
    """
    Whether a vehicle's planner worked, from its plans' main decisions ({"decision": ..., "details": {...}}): not if it
    produced no plan, or if at least FAILING_PLANNER_SHARE of its plans are "not ready" or carry a planning error. Shared
    by the health check (whether to retry) and scripts/scenario_outcomes_analysis.py (how to report).
    """
    decisions = [d or {} for d in main_decisions]
    if not decisions:
        return False
    failing = sum(1 for d in decisions if d.get("decision") == "not_ready" or "PLANNING_ERROR" in str(d.get("details", {})))
    return failing < FAILING_PLANNER_SHARE * len(decisions)


def only_non_interesting(problems: List[str]) -> bool:
    """
    Whether every problem is Apollo's own behaviour (vehicles waiting with a working planner): not worth a retry
    """
    return bool(problems) and all(NON_INTERESTING in problem for problem in problems)


def health_problems(conversion: TraceConversion, collision_steps = None) -> List[str]:
    """
    Verify if the execution can be used.
    Empty if healthy.
    `collision_steps`: each vehicle's first collision step, where its evaluation ends.
    """
    problems = []
    collision_steps = collision_steps or {}

    for vehicle_id, vehicle in conversion.vehicles.items():
        name = f"vehicle {vehicle_id} ({vehicle.container})"
        if vehicle.obstacle is None:
            problems.append(f"{name} did not run (no localization)")
            continue

        collision = collision_steps.get(vehicle_id)
        if vehicle.first_motion_step is None and collision is None:
            if planner_working([plan.main_decision for plan in vehicle.plans]):
                problems.append(f"{name} never moved (planner active: {NON_INTERESTING})")
            else:
                problems.append(f"{name} never moved (planner not working)")
            continue

        if vehicle.mission_complete_step is not None:
            continue

        if collision is None:
            last_step = vehicle.last_time_step
        else:
            last_step = min(vehicle.last_time_step, collision)

        plan_steps = [p.time_step for p in vehicle.plans]
        if not plan_steps:
            problems.append(f"{name} received no plan at all")
            continue

        idle = (last_step - max(plan_steps)) * conversion.dt
        if idle >= PLANNING_STOPPED_LIMIT:
            problems.append(f"{name} lost its planning: no plan during the last {idle:.1f} s of its run, mission not complete")
            
    return problems