using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Core;

/// <summary>Shared production-order resolution and timed evaluation for planners.</summary>
public static class PlanningHelper
{
    /// <summary>Resolves the required starts and total event depth for the same order.</summary>
    /// <remarks>A named batch takes precedence over the standard product count.</remarks>
    /// <exception cref="ArgumentException">The problem cannot accept named products.</exception>
    public static (Restriction Restriction, int Depth) ResolveBatch(ISchedulingProblem problem,
        PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        if (options?.ProductBatch is { } batch)
        {
            if (problem is not IMultiProductProblem multi)
                throw new ArgumentException("Named batches require an IMultiProductProblem.", nameof(problem));

            return (multi.InitialRestriction(batch), multi.ComputeDepth(batch));
        }

        int products = options?.Products ?? 1;
        ArgumentOutOfRangeException.ThrowIfNegative(products);
        return (problem.InitialRestrition(products), checked(problem.Depth * products));
    }

    /// <summary>Returns only controllable firings, preserving order and repetitions.</summary>
    public static AbstractEvent[] ExtractControllable(IEnumerable<AbstractEvent> sequence) =>
        sequence.Where(e => e.IsControllable).ToArray();

    /// <summary>Dispatches the given starts in order, inserting and draining timed completions.</summary>
    public static AbstractEvent[] CompleteControllableSequence(ISchedulingProblem problem,
        IEnumerable<AbstractEvent> sequence, PlanningOptions? options = null) =>
        Replay(problem, sequence, options ?? new(), true).Steps.Select(step => step.Event).ToArray();

    /// <summary>Simulates a candidate and computes metrics and optional validation for the actual firings.</summary>
    /// <remarks>
    /// Supply <paramref name="batchRestriction"/> to validate a custom order instead of the options' order.
    /// Logical schedules can request automatic completion. Stochastic replay also dispatches the controllable
    /// subsequence, so the returned order can differ from the input even when completion is not requested.
    /// </remarks>
    public static PlanningResult BuildResult(string algorithmName, ISchedulingProblem problem,
        IEnumerable<AbstractEvent> sequence, double elapsedMs, long nodesExplored, PlanningOptions? options = null,
        IReadOnlyDictionary<string, object>? metadata = null, Restriction? batchRestriction = null,
        bool autoCompleteUncontrollables = false)
    {
        options ??= new();
        var trace = Replay(problem, sequence, options, autoCompleteUncontrollables);
        var events = trace.Steps.Select(step => step.Event).ToArray();
        ValidationResult? validation = null;
        if (options.ValidateResult)
        {
            batchRestriction ??= ResolveBatch(problem, options).Restriction;
            // The validator only knows nominal clocks. Sampled clocks were enforced during replay.
            validation = SequenceValidator.Validate(problem, events, batchRestriction: batchRestriction,
                checkTiming: options.DurationModel is null or DeterministicDurationModel);
        }

        var metrics = ScheduleMetricsCalculator.Compute(algorithmName, trace, validation, elapsedMs);
        return new PlanningResult(algorithmName, events, trace.Makespan, trace.TotalEnergy, elapsedMs,
            nodesExplored, metrics, validation, trace, metadata);
    }

    private static SimulationTrace Replay(ISchedulingProblem problem, IEnumerable<AbstractEvent> sequence,
        PlanningOptions options, bool autoComplete)
    {
        ArgumentNullException.ThrowIfNull(problem);
        return TimedSequenceSimulator.Simulate(problem, sequence, energyProfile: options.EnergyProfile,
            durationModel: options.DurationModel, rng: new Random(options.Seed),
            autoCompleteUncontrollables: autoComplete);
    }
}
