using System;
using PlanningAlgorithms.Core;
using PlanningDES;

namespace PlanningAlgorithms.Metaheuristics;

/// <summary>Builds the seed lots with SCO, then searches across lot boundaries.</summary>
public sealed class ScoConcatVnsAlgorithm : IPlanningAlgorithm
{
    private readonly ScoAlgorithm _sco;

    /// <summary>Configures chunk optimization and the number of shake/local-search iterations.</summary>
    /// <param name="chunkSize">Number of standard batches or integral product mixes per chunk.</param>
    /// <param name="vnsIterations">Zero returns the initial concatenation without neighborhood search.</param>
    /// <param name="scoIterations">Number of SCO trials per distinct chunk size.</param>
    public ScoConcatVnsAlgorithm(int chunkSize = 1, int vnsIterations = 60, int scoIterations = 80)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkSize);
        ArgumentOutOfRangeException.ThrowIfNegative(vnsIterations);
        ChunkSize = chunkSize;
        VnsIterations = vnsIterations;
        _sco = new ScoAlgorithm(scoIterations);
    }

    /// <summary>Requested size of a full chunk.</summary>
    public int ChunkSize { get; }

    /// <summary>Maximum number of whole-order shake/local-search iterations.</summary>
    public int VnsIterations { get; }

    /// <inheritdoc/>
    public string Name => "SCO-Concat-VNS";

    /// <inheritdoc/>
    public string Description => "Optimizes overlapping SCO lots by swap, insertion and 2-opt neighborhoods.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var lsge = new LsgeEvaluator(problem, options ?? new());
        return BatchConcatenation.Plan(lsge, Name, ChunkSize,
            batch => _sco.Optimize(lsge, batch).Sequence, VnsIterations);
    }
}
