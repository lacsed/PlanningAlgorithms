using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms;

public static partial class Algorithms
{
    /// <summary>Maximizes accumulated parallelism subject to event clocks.</summary>
    public static AbstractEvent[] PMT(ISchedulingProblem problem, int products, int limiar = 0,
        bool controllableFirst = false)
    {
        var (restriction, depth) = PlanningHelper.ResolveBatch(problem, new() { Products = products });
        return PMT(problem, restriction, depth, limiar, controllableFirst);
    }

    /// <summary>Runs PMT with explicit controllable counts and total event depth.</summary>
    public static AbstractEvent[] PMT(ISchedulingProblem problem, Restriction restriction, int depth,
        int limiar = 0, bool controllableFirst = false) =>
        ClassicSearch.Run(ClassicMethod.PMT, problem, restriction, depth,
            new() { ParallelThreshold = limiar, ControllableFirst = controllableFirst }).Sequence;
}

/// <summary>Maximizes accumulated parallelism subject to event clocks.</summary>
public sealed class PmtAlgorithm : IPlanningAlgorithm
{
    /// <inheritdoc/>
    public string Name => nameof(Algorithms.PMT);

    /// <inheritdoc/>
    public string Description => "Maximizes accumulated parallelism subject to event clocks.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var (restriction, depth) = PlanningHelper.ResolveBatch(problem, options);
        return Solve(problem, restriction, depth, options);
    }

    /// <summary>Plans and validates an explicit order in place of the batch specified in the options.</summary>
    public PlanningResult Solve(ISchedulingProblem problem, Restriction restriction, int depth,
        PlanningOptions? options = null) =>
        ClassicSearch.Solve(ClassicMethod.PMT, problem, restriction, depth, options ?? new());
}
