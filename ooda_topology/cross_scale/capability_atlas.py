"""Versioned capacity measurement; old n<=20 services and evidence are untouched."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import itertools
import json
from math import ceil, comb, isfinite, log
from time import perf_counter

from ooda_topology.core import OODAConfiguration, validate_topology
from ooda_topology.cross_scale.constructive_certificate import evaluate_certified_or_strict
from ooda_topology.cross_scale.live_generation import _feasible
from ooda_topology.cross_scale.protocol import (
    GenerationCondition, TaskConstraints, TaskPreset, TaskProfile,
)
from ooda_topology.cross_scale.simple_constructive import build_method_pool
from ooda_topology.cross_scale.task_redundancy import build_task_pool
from ooda_topology.cross_scale.task_redundancy_service_v1_1 import exact_r1_upper_bound
from ooda_topology.search.performance_core_factorization import edges_to_performance_core

VERSION = 'capability-atlas-service-1.0.0'


def exact_configuration_id(configuration: OODAConfiguration) -> str:
    """Closed rank in the same lexicographic positive-composition catalogue."""
    n = configuration.node_count
    o, r, d, _ = configuration.configuration_tuple
    index = comb(n-1, 3) - comb(n-o, 3) + (r-1)*(n-o-1) - (r-1)*r//2 + d
    return f'N{n}_C{index:03d}'


@dataclass(frozen=True, slots=True)
class ScalableCondition(GenerationCondition):
    @property
    def configuration_id(self):
        return exact_configuration_id(self.configuration)


def allocate_roles(n: int, weights: list[int]) -> tuple[int, ...]:
    if type(n) is not int or n < 4 or len(weights) != 4 or any(w <= 0 for w in weights):
        raise ValueError('Require n>=4 and four positive integer weights')
    total = sum(weights)
    quotients = [divmod((n-4)*w, total) for w in weights]
    counts = [1+q for q, _ in quotients]
    for i in sorted(range(4), key=lambda i: (-quotients[i][1], i))[:n-sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def task_profile(spec: dict) -> TaskProfile:
    name = spec['task']
    task = spec['thresholds']
    preset = {'fast_low_error': TaskPreset.FAST_SETTLING, 'balanced': TaskPreset.BALANCED,
              'robust': TaskPreset.HIGH_ROBUSTNESS}[name]
    return TaskProfile(preset=preset, constraints=TaskConstraints(
        minimum_r1=Fraction(*task['minimum_r1']), maximum_settling_time=task['maximum_t'],
        maximum_error_energy=task['maximum_j']))


def make_job(protocol: dict, *, phase: str, n: int, role: str, factor: list[int],
             task: str, method: str, seed: int) -> dict:
    job = {'phase': phase, 'node_count': n, 'role_profile': role,
           'configuration': list(allocate_roles(n, protocol['role_profiles'][role])),
           'edge_factor': factor, 'edge_budget': ceil(Fraction(*factor)*(n-1)),
           'task': task, 'thresholds': protocol['tasks'][task], 'method': method, 'seed': seed,
           'candidate_cap': protocol['candidate_cap'], 'strict_budget': protocol['strict_budget']}
    job['unit_id'] = sha256(json.dumps(job, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return job


def jobs_for_scale(protocol: dict, phase: str, n: int) -> list[dict]:
    return [make_job(protocol, phase=phase, n=n, role=role, factor=factor,
                     task=task, method=method, seed=seed)
            for role, factor, task, method, seed in itertools.product(
                protocol['role_profiles'], protocol['edge_factors'], protocol['tasks'],
                protocol['methods'], protocol['seeds'])]


def qualify(row: dict, condition: GenerationCondition, profile: TaskProfile) -> bool:
    """Task-qualified quality requires legality, exact m, certification and all constraints."""
    edges = tuple(tuple(e) for e in row['edges'])
    try:
        valid = validate_topology(condition.configuration, edges)
    except ValueError:
        return False
    if not valid.is_root_reachable or len(edges) != len(set(edges)):
        return False
    if len(edges) != condition.edge_budget:
        return False
    return bool(row.get('strictly_verified') and row['edge_count'] == condition.edge_budget
                and all(isfinite(row[k]) for k in ('R1', 'T_0.02_math', 'J_wc'))
                and _feasible(row, profile))


def summarize_quality(rows: list[dict], job: dict) -> dict:
    unique = {row['topology_id']: row for row in rows}
    if len(unique) != len(rows):
        raise ValueError('Duplicate output identities are not independent outputs')
    good = [r for r in rows if r['quality_pass']]
    pairs = list(itertools.combinations(good, 2))
    distances = []
    for a, b in pairs:
        x, y = (set(tuple(e) for e in r['edges']) for r in (a, b))
        distances.append(1-len(x & y)/len(x | y))
    signatures = {(Fraction(r['survive_count'], r['edge_count']), round(r['T_0.02_math'], 6),
                   round(r['J_wc'], 6)) for r in good}
    return {'evaluated_outputs': len(rows), 'quality_outputs': len(good),
            'output_quality_fraction': len(good)/len(rows) if rows else None,
            'run_found_quality': bool(good), 'library_at_least_two': len(good) >= 2,
            'quality_edge_jaccard_mean': sum(distances)/len(distances) if distances else None,
            'quality_metric_signatures_rounded6': len(signatures),
            'unverified_retained_candidates': max(0, job.get('retained_candidates', 0)-len(rows))}


def execute_job(job: dict) -> dict:
    """No file writes, target caches, training or changes to historical evaluation policy."""
    started = perf_counter()
    condition = ScalableCondition(job['node_count'], OODAConfiguration(*job['configuration']),
                                  job['edge_budget'])
    profile = task_profile(job)
    if not 4 <= condition.node_count <= 256:
        raise ValueError('This protocol supports n=4..256')
    cap, budget = job['candidate_cap'], job['strict_budget']
    if not 1 <= budget <= 48 or not budget+2 <= cap <= 96:
        raise ValueError('Require strict+2<=cap<=96 and 1<=strict<=48')
    upper = exact_r1_upper_bound(condition)
    base = {**job, 'version': VERSION, 'configuration_id': condition.configuration_id,
            'necessary_R1_upper_fraction': [upper.numerator, upper.denominator], 'rows': []}
    constraints = profile.constraints
    impossible = (constraints.minimum_r1 > upper or constraints.maximum_settling_time < log(50)
                  or constraints.maximum_error_energy < .5)
    if impossible:
        return {**base, **summarize_quality([], job), 'status': 'necessary_bound_excluded',
                'strict_evaluations': 0, 'retained_candidates': 0, 'attempted_proposals': 0,
                'construction_ranking_seconds': 0, 'strict_seconds': 0,
                'pipeline_seconds': perf_counter()-started}
    generation = perf_counter()
    if job['method'] == 'task_redundancy_v1':
        pool = build_task_pool(condition, task_profile=profile, count=cap, seed=job['seed'],
                               protected_prefix=budget)
    else:
        pool = build_method_pool(condition, method=job['method'], count=cap, seed=job['seed'])
    construction_seconds = perf_counter()-generation
    candidates = {item.topology_id: item for item in pool.candidates}
    strict_started = perf_counter()
    rows = []
    for rank, identity in enumerate(pool.ranking[:budget], 1):
        candidate = candidates[identity]
        edges = tuple(candidate.canonical_edges)
        root_incoming, code = edges_to_performance_core(condition.configuration, edges)
        if root_incoming or len(edges) != condition.edge_budget:
            raise ValueError('Candidate violates fixed root-free condition')
        value, backend = evaluate_certified_or_strict(identity, code, condition.node_count-1)
        row = {'topology_id': identity, 'rank': rank, 'edges': [list(e) for e in edges],
               'edge_count': value.edge_count, 'survive_count': value.survive_count,
               'R1': value.retention, 'T_0.02_math': value.settling_time, 'J_wc': value.energy,
               'strictly_verified': True, 'backend': backend,
               'settling_interval_width': value.settling_interval_width,
               'lyapunov_residual_relative': value.lyapunov_residual_relative,
               'root_outgoing_share': sum(a == 'OBS1' for a, _ in edges)/len(edges)}
        row['quality_pass'] = qualify(row, condition, profile)
        row['r1_margin'] = float(Fraction(value.survive_count, value.edge_count)-constraints.minimum_r1)
        row['t_margin'] = constraints.maximum_settling_time-value.settling_time
        row['j_margin'] = constraints.maximum_error_energy-value.energy
        row['families'] = [name for name, ids in getattr(pool, 'family_membership', {}).items()
                           if identity in ids] or [job['method']]
        rows.append(row)
    strict_seconds = perf_counter()-strict_started
    base['rows'] = rows
    retained = len(pool.candidates)
    summary = summarize_quality(rows, {**job, 'retained_candidates': retained})
    return {**base, **summary, 'status': 'quality_found' if summary['run_found_quality'] else 'budget_not_found',
            'retained_candidates': retained, 'strict_evaluations': len(rows),
            'attempted_proposals': pool.attempted_proposals,
            'construction_ranking_seconds': construction_seconds, 'strict_seconds': strict_seconds,
            'pipeline_seconds': perf_counter()-started}
