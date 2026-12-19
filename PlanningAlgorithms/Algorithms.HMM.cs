using System.Collections.Generic;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms;

/// <summary>Sequence-only entry points for the classic planning algorithms.</summary>
public static partial class Algorithms
{
    /// <summary>Heuristically minimizes makespan by comparing paths with equivalent event clocks.</summary>
    public static AbstractEvent[] HMM(ISchedulingProblem problem, int products, int limiar = 100,
        bool controllableFirst = true)
    {
        var (restriction, depth) = PlanningHelper.ResolveBatch(problem, new() { Products = products });
        return HMM(problem, restriction, depth, limiar, controllableFirst);
    }

    /// <summary>Runs HMM with explicit controllable counts and total event depth.</summary>
    public static AbstractEvent[] HMM(ISchedulingProblem problem, Restriction restriction, int depth,
        int limiar = 100, bool controllableFirst = true) =>
        ClassicSearch.Run(ClassicMethod.HMM, problem, restriction, depth,
            new() { ParallelThreshold = limiar, ControllableFirst = controllableFirst }).Sequence;
}

/// <summary>Heuristically minimizes makespan by comparing paths with equivalent event clocks.</summary>
public sealed class HmmAlgorithm : IPlanningAlgorithm
{
    // HMM compares elapsed times only after the remaining clocks agree, even on a hash collision.
    internal static readonly IEqualityComparer<Scheduler> ClockComparer = EqualityComparer<Scheduler>.Create(
        (left, right) => left is null ? right is null : left.ClocksEqual(right),
        clocks => clocks.GetClockHash());

    /// <inheritdoc/>
    public string Name => nameof(Algorithms.HMM);

    /// <inheritdoc/>
    public string Description => "Heuristically minimizes makespan by comparing paths with equivalent event clocks.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null) =>
        ClassicSearch.Solve(ClassicMethod.HMM, problem, options ?? new());

    /// <summary>Plans and validates an explicit order in place of the batch specified in the options.</summary>
    public PlanningResult Solve(ISchedulingProblem problem, Restriction restriction, int depth,
        PlanningOptions? options = null) =>
        ClassicSearch.Solve(ClassicMethod.HMM, problem, restriction, depth, options ?? new());
}
