"""
GeneticCalibrator — evolves a population of CalibrationParams toward
minimizing the delta between real and simulated drop-off rates.

=== Why Genetic Algorithm ===

The proportional feedback controller (current adjuster) has a critical
weakness: it assumes the relationship between scoring offsets and drop-off
rates is smooth and monotone. In practice it isn't:
  - Multiple nodes interact (emotional state chains across the flow)
  - The LLM's response to offset instructions is non-linear
  - Different persona archetypes respond differently to the same offsets
  - Local minima exist — proportional control gets stuck

A Genetic Algorithm (GA) addresses these by exploring a *population* of
candidate parameter sets simultaneously, using selection pressure, crossover
(recombination), and mutation to escape local minima and sample the full
parameter landscape.

=== Algorithm ===

  Population: N genomes, each a dict of per-node scoring offsets
  Initialization: random perturbations of current best params (±noise)
  Fitness: -convergence_metric (higher fitness = smaller delta from real data)

  Per generation:
    1. Evaluate each genome (simulate + compute delta → fitness)
    2. Elitism: top-E genomes survive unchanged
    3. Tournament selection: pick parent pairs (size-K tournaments)
    4. Crossover: uniform blend — each gene taken from parent_A or parent_B
       with probability alpha (defaults to 0.5)
    5. Mutation: each gene perturbed by N(0, σ) with prob p_mutation
    6. Clamp all offsets to [-MAX_OFFSET, MAX_OFFSET]
    7. Repeat for G generations

  Result: best genome → convert to CalibrationParams → save as new config

=== Integration with Calibration Engine ===

  In "genetic" mode, the CalibrationEngine runs one GA per calibration
  invocation. Each genome evaluation = one full simulation run. Since GA
  requires POPULATION_SIZE × GENERATIONS simulation runs, it's expensive
  but produces much better param sets.

  In "auto" mode, the engine starts with proportional control and switches
  to GA when a plateau is detected (consecutive iterations with < 1% loss
  improvement).

=== TRIBE + Emotion Constraints ===

  TRIBE brain activation bounds are hard constraints — genomes that violate
  them (trust > amygdala-derived ceiling) are clamped during fitness evaluation.
  Emotion mismatch signals bias the initial population toward better starting points.
"""

from __future__ import annotations

import logging
import random
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

from src.calibration.models import (
    CalibrationParams,
    DeltaReport,
    GAGenome,
    GAGenerationRecord,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

POPULATION_SIZE = 8      # candidates per generation
ELITE_SIZE = 2           # top genomes that survive unchanged
TOURNAMENT_SIZE = 3      # candidates compared in each selection tournament
CROSSOVER_ALPHA = 0.5    # probability of taking gene from parent A vs B
MUTATION_PROB = 0.25     # probability of mutating each gene
MUTATION_STD_INITIAL = 0.6   # Gaussian noise σ at generation 1
MUTATION_STD_DECAY = 0.85    # std shrinks each generation (exploitation focus)
MAX_OFFSET = 3.0         # hard clamp per gene
PERSONA_MIX_ARCHETYPES = [
    "The Skeptic", "The Pragmatist", "The Enthusiast",
    "The Confused Novice", "The Privacy Guardian",
]


def _clamp(v: float, lo: float = -MAX_OFFSET, hi: float = MAX_OFFSET) -> float:
    return max(lo, min(hi, v))


def _genome_to_params(genome: GAGenome, base: CalibrationParams) -> CalibrationParams:
    """Convert a GAGenome to a CalibrationParams object."""
    # Build persona mix hint from weights
    hint = None
    if genome.persona_mix_weights:
        top = sorted(genome.persona_mix_weights, key=genome.persona_mix_weights.get, reverse=True)
        dominant = top[0] if top else None
        subordinate = top[-1] if len(top) > 1 else None
        if dominant and subordinate and genome.persona_mix_weights.get(dominant, 0) > 0.35:
            hint = (
                f"— CALIBRATION: skew toward '{dominant}' archetype personas "
                f"(reduce '{subordinate}' representation). Based on real analytics fit."
            )

    return CalibrationParams(
        scoring_anchor_offsets=genome.scoring_offsets,
        completion_rate_target=genome.completion_rate_target or base.completion_rate_target,
        persona_mix_hint=hint or base.persona_mix_hint,
        tribe_score_overrides=base.tribe_score_overrides,  # tribe bounds are not evolved — they are hard constraints
    )


# ---------------------------------------------------------------------------
# GeneticCalibrator
# ---------------------------------------------------------------------------

class GeneticCalibrator:
    """
    Evolves a population of CalibrationParams candidates across generations.

    Usage (from CalibrationEngine):
        gc = GeneticCalibrator()
        population = gc.initialize_population(current_params, delta_report)
        for generation in range(NUM_GENERATIONS):
            for genome in population:
                # evaluate: run simulation → compute fitness
                genome.fitness = -convergence_metric
            history = gc.record_generation(generation, population)
            population = gc.evolve(population, generation)
        best = gc.best_genome(population)
        new_params = gc.genome_to_params(best, current_params)
    """

    def initialize_population(
        self,
        current_params: CalibrationParams,
        delta_report: DeltaReport,
        generation: int = 0,
        emotion_signals: Optional[Dict[str, Any]] = None,
    ) -> List[GAGenome]:
        """
        Create initial population by perturbing current params.

        Strategy:
          - Genome 0: current best params (unchanged — elitist seed)
          - Genome 1: proportional controller's best estimate (informed seed)
          - Genomes 2-N: random perturbations with node-targeted noise
            (nodes with critical severity get wider perturbation)

        Emotion signal integration: if emotion signals are present for critical
        nodes, bias the initial population toward the emotion-implied direction
        (e.g. high anxiety → negative trust offsets in initial genomes).
        """
        population: List[GAGenome] = []

        # Genome 0: current best (zero noise — pure elitist seed)
        population.append(GAGenome(
            genome_id=uuid.uuid4().hex[:6],
            generation=generation,
            scoring_offsets=dict(current_params.scoring_anchor_offsets),
            completion_rate_target=current_params.completion_rate_target,
        ))

        # Genome 1: proportional-controller estimate from delta report (informed seed)
        informed_offsets = self._proportional_estimate(
            delta_report, current_params.scoring_anchor_offsets
        )
        population.append(GAGenome(
            genome_id=uuid.uuid4().hex[:6],
            generation=generation,
            scoring_offsets=informed_offsets,
            completion_rate_target=current_params.completion_rate_target,
        ))

        # Genomes 2-(N-1): random perturbations
        critical_nodes = set(delta_report.critical_nodes)
        moderate_nodes = set(delta_report.moderate_nodes)

        while len(population) < POPULATION_SIZE:
            new_offsets: Dict[str, Dict[str, float]] = {}

            # Start from current offsets
            for node_id, existing in current_params.scoring_anchor_offsets.items():
                new_offsets[node_id] = dict(existing)

            # Add noise: wider for critical nodes, narrower for OK nodes
            for node_id, delta in delta_report.node_deltas.items():
                if delta.skipped:
                    continue
                sigma = MUTATION_STD_INITIAL
                if node_id in critical_nodes:
                    sigma = 1.0
                elif node_id in moderate_nodes:
                    sigma = 0.5
                else:
                    sigma = 0.2

                base_t = current_params.scoring_anchor_offsets.get(node_id, {}).get("trust_offset", 0.0)
                base_v = current_params.scoring_anchor_offsets.get(node_id, {}).get("value_offset", 0.0)
                base_c = current_params.scoring_anchor_offsets.get(node_id, {}).get("clarity_offset", 0.0)

                # Emotion signal bias: if real users are anxious, push toward negative trust
                emotion_bias = 0.0
                if emotion_signals and node_id in emotion_signals:
                    sig = emotion_signals[node_id]
                    gap = getattr(sig, "expected_anxiety", 0) - getattr(sig, "sim_anxiety", 0)
                    emotion_bias = -gap * 0.5  # negative gap → pull toward negative trust

                new_offsets[node_id] = {
                    "trust_offset":   _clamp(base_t + random.gauss(emotion_bias, sigma)),
                    "value_offset":   _clamp(base_v + random.gauss(emotion_bias * 0.7, sigma * 0.8)),
                    "clarity_offset": _clamp(base_c + random.gauss(emotion_bias * 0.3, sigma * 0.4)),
                }

            # Random persona archetype weights
            weights = self._random_persona_weights()

            population.append(GAGenome(
                genome_id=uuid.uuid4().hex[:6],
                generation=generation,
                scoring_offsets=new_offsets,
                persona_mix_weights=weights,
                completion_rate_target=current_params.completion_rate_target,
            ))

        return population

    def evolve(
        self,
        population: List[GAGenome],
        generation: int,
    ) -> List[GAGenome]:
        """
        Produce next generation from evaluated population.

        Steps:
          1. Sort by fitness (descending)
          2. Keep top ELITE_SIZE unchanged
          3. Fill rest via selection → crossover → mutation
        """
        if not all(g.fitness is not None for g in population):
            raise ValueError("All genomes must be evaluated (fitness != None) before evolving.")

        sorted_pop = sorted(population, key=lambda g: g.fitness, reverse=True)
        next_gen: List[GAGenome] = []

        # Elitism: top-E survive
        for elite in sorted_pop[:ELITE_SIZE]:
            next_gen.append(GAGenome(
                genome_id=elite.genome_id,
                generation=generation + 1,
                scoring_offsets=dict(elite.scoring_offsets),
                persona_mix_weights=dict(elite.persona_mix_weights),
                completion_rate_target=elite.completion_rate_target,
                fitness=None,  # will be re-evaluated
            ))

        # Adaptive mutation std: shrinks as generations progress (exploitation focus)
        mutation_std = MUTATION_STD_INITIAL * (MUTATION_STD_DECAY ** generation)

        # Fill rest via crossover + mutation
        while len(next_gen) < POPULATION_SIZE:
            parent_a = self._tournament_select(sorted_pop)
            parent_b = self._tournament_select(sorted_pop)
            child = self._crossover(parent_a, parent_b, generation)
            child = self._mutate(child, mutation_std)
            next_gen.append(child)

        return next_gen

    def record_generation(
        self, generation: int, population: List[GAGenome]
    ) -> GAGenerationRecord:
        """Record stats for one generation."""
        evaluated = [g for g in population if g.fitness is not None]
        fitnesses = [g.fitness for g in evaluated]
        best_fitness = max(fitnesses) if fitnesses else 0.0
        mean_fitness = sum(fitnesses) / len(fitnesses) if fitnesses else 0.0

        logger.info(
            "GA generation %d: best_fitness=%.3f mean_fitness=%.3f pop_size=%d",
            generation, best_fitness, mean_fitness, len(population),
        )

        return GAGenerationRecord(
            generation=generation,
            population=evaluated,
            best_fitness=best_fitness,
            mean_fitness=mean_fitness,
            convergence_metric=-best_fitness,  # fitness is negated convergence metric
        )

    def best_genome(self, population: List[GAGenome]) -> GAGenome:
        """Return the genome with highest fitness."""
        evaluated = [g for g in population if g.fitness is not None]
        if not evaluated:
            raise ValueError("No evaluated genomes in population.")
        return max(evaluated, key=lambda g: g.fitness)

    def genome_to_params(
        self, genome: GAGenome, base: CalibrationParams
    ) -> CalibrationParams:
        return _genome_to_params(genome, base)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _tournament_select(self, sorted_pop: List[GAGenome]) -> GAGenome:
        """Sample TOURNAMENT_SIZE candidates, return the fittest."""
        candidates = random.sample(sorted_pop, min(TOURNAMENT_SIZE, len(sorted_pop)))
        return max(candidates, key=lambda g: g.fitness or float("-inf"))

    def _crossover(
        self, parent_a: GAGenome, parent_b: GAGenome, generation: int
    ) -> GAGenome:
        """
        Uniform crossover: for each (node_id, offset_key) gene,
        randomly choose from parent A or parent B.
        """
        child_offsets: Dict[str, Dict[str, float]] = {}

        all_nodes = set(parent_a.scoring_offsets) | set(parent_b.scoring_offsets)
        for node_id in all_nodes:
            a_node = parent_a.scoring_offsets.get(node_id, {})
            b_node = parent_b.scoring_offsets.get(node_id, {})
            child_offsets[node_id] = {
                "trust_offset":   a_node.get("trust_offset", 0.0) if random.random() < CROSSOVER_ALPHA
                                  else b_node.get("trust_offset", 0.0),
                "value_offset":   a_node.get("value_offset", 0.0) if random.random() < CROSSOVER_ALPHA
                                  else b_node.get("value_offset", 0.0),
                "clarity_offset": a_node.get("clarity_offset", 0.0) if random.random() < CROSSOVER_ALPHA
                                  else b_node.get("clarity_offset", 0.0),
            }

        # Blend persona mix weights
        child_weights: Dict[str, float] = {}
        for arch in PERSONA_MIX_ARCHETYPES:
            wa = parent_a.persona_mix_weights.get(arch, 0.2)
            wb = parent_b.persona_mix_weights.get(arch, 0.2)
            child_weights[arch] = wa if random.random() < CROSSOVER_ALPHA else wb
        # Normalise
        total = sum(child_weights.values())
        child_weights = {k: round(v / total, 3) for k, v in child_weights.items()}

        cr = (parent_a.completion_rate_target or 0) if random.random() < 0.5 \
             else (parent_b.completion_rate_target or 0)

        return GAGenome(
            genome_id=uuid.uuid4().hex[:6],
            generation=generation + 1,
            scoring_offsets=child_offsets,
            persona_mix_weights=child_weights,
            completion_rate_target=cr or None,
        )

    def _mutate(self, genome: GAGenome, mutation_std: float) -> GAGenome:
        """Gaussian mutation on each gene with probability MUTATION_PROB."""
        new_offsets: Dict[str, Dict[str, float]] = {}
        for node_id, offsets in genome.scoring_offsets.items():
            new_offsets[node_id] = {}
            for k, v in offsets.items():
                if random.random() < MUTATION_PROB:
                    new_offsets[node_id][k] = _clamp(v + random.gauss(0, mutation_std))
                else:
                    new_offsets[node_id][k] = v

        # Mutate persona weights
        new_weights = dict(genome.persona_mix_weights)
        for arch in list(new_weights):
            if random.random() < MUTATION_PROB:
                new_weights[arch] = max(0.05, new_weights[arch] + random.gauss(0, 0.1))
        total = sum(new_weights.values())
        if total > 0:
            new_weights = {k: round(v / total, 3) for k, v in new_weights.items()}

        # Mutate completion rate
        cr = genome.completion_rate_target
        if cr is not None and random.random() < MUTATION_PROB:
            cr = max(5.0, min(100.0, cr + random.gauss(0, 5.0)))

        return GAGenome(
            genome_id=uuid.uuid4().hex[:6],
            generation=genome.generation,
            scoring_offsets=new_offsets,
            persona_mix_weights=new_weights,
            completion_rate_target=cr,
        )

    def _proportional_estimate(
        self,
        report: DeltaReport,
        current_offsets: Dict[str, Dict[str, float]],
        gain: float = 0.08,
    ) -> Dict[str, Dict[str, float]]:
        """
        Build the proportional-controller's best estimate as an informed seed.
        This gives the GA a head start near the proportional estimate.
        """
        result = dict(current_offsets)
        for node_id, delta in report.node_deltas.items():
            if delta.skipped or delta.severity == "ok":
                continue
            d = delta.drop_off_delta_pct
            trust_adj = _clamp(-d * gain)
            value_adj = _clamp(-d * gain * 0.7)
            clarity_adj = _clamp(-d * gain * 0.3)
            old = current_offsets.get(node_id, {})
            result[node_id] = {
                "trust_offset":   round(0.65 * trust_adj   + 0.35 * old.get("trust_offset", 0.0), 2),
                "value_offset":   round(0.65 * value_adj   + 0.35 * old.get("value_offset", 0.0), 2),
                "clarity_offset": round(0.65 * clarity_adj + 0.35 * old.get("clarity_offset", 0.0), 2),
            }
        return result

    def _random_persona_weights(self) -> Dict[str, float]:
        """Generate random persona archetype weights that sum to 1."""
        raw = {arch: max(0.05, random.gauss(0.2, 0.1)) for arch in PERSONA_MIX_ARCHETYPES}
        total = sum(raw.values())
        return {k: round(v / total, 3) for k, v in raw.items()}


# Module-level singleton
genetic_calibrator = GeneticCalibrator()
