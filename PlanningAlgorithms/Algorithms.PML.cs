using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms;

public static partial class Algorithms
{
    /// <summary>Maximizes accumulated parallelism using logical transitions without clock constraints.</summary>
    /// <remarks>Returns the logical order. Use <see cref="PmlAlgorithm"/> for timed replay.</remarks>
    public static AbstractEvent[] PML(ISchedulingProblem problem, int products, int limiar = 0,
        bool controllableFirst = false)
    {
        var (restriction, depth) = PlanningHelper.ResolveBatch(problem, new() { Products = products });
        return PML(problem, restriction, depth, limiar, controllableFirst);
    }

    /// <summary>Runs PML with explicit controllable counts and total event depth.</summary>
    public static AbstractEvent[] PML(ISchedulingProblem problem, Restriction restriction, int depth,
        int limiar = 0, bool controllableFirst = false) =>
        ClassicSearch.Run(ClassicMethod.PML, problem, restriction, depth,
            new() { ParallelThreshold = limiar, ControllableFirst = controllableFirst }).Sequence;
}

/// <summary>Maximizes accumulated parallelism using logical transitions without clock constraints.</summary>
/// <remarks>Replays the logical plan's controllable subsequence with timed completions.</remarks>
public sealed class PmlAlgorithm : IPlanningAlgorithm
{
    /// <inheritdoc/>
    public string Name => nameof(Algorithms.PML);

    /// <inheritdoc/>
    public string Description => "Maximizes accumulated parallelism using logical transitions without clock constraints.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var (restriction, depth) = PlanningHelper.ResolveBatch(problem, options);
        return Solve(problem, restriction, depth, options);
    }

    /// <summary>Plans and validates an explicit order in place of the batch specified in the options.</summary>
    public PlanningResult Solve(ISchedulingProblem problem, Restriction restriction, int depth,
        PlanningOptions? options = null) =>
        ClassicSearch.Solve(ClassicMethod.PML, problem, restriction, depth, options ?? new());
}
