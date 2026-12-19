using System;
using System.Collections.Generic;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

/// <summary>SCO-Concat with variable neighborhood search over the complete order's starts.</summary>
/// <remarks>Each move is repaired by timed supervisor dispatch. Only a strictly shorter complete
/// schedule replaces the incumbent, and its actual firing order seeds the next neighborhood.</remarks>
public sealed class ScoConcatVnsAlgorithm : IPlanningAlgorithm
{
    private readonly ScoAlgorithm _sco;

    /// <summary>Configures chunk optimization and the number of whole-order neighborhood trials.</summary>
    /// <param name="chunkSize">Number of standard batches or integral product mixes per chunk.</param>
    /// <param name="vnsIterations">Number of moves to try; zero returns the initial concatenation.</param>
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

    /// <summary>Maximum number of whole-order neighborhood trials.</summary>
    public int VnsIterations { get; }

    /// <inheritdoc/>
    public string Name => "SCO-Concat-VNS";

    /// <inheritdoc/>
    public string Description => "Improves concatenated SCO schedules by swapping, relocating and reversing starts.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var run = new SupervisorSearch(problem, options ?? new());
        var metadata = new Dictionary<string, object> { [nameof(VnsIterations)] = VnsIterations };
        var initial = BatchConcatenation.Plan(run, Name, ChunkSize,
            (order, depth) => _sco.Optimize(run, order, depth).Sequence, metadata);
        var best = new Schedule(initial.Sequence, initial.Makespan);
        var starts = PlanningHelper.ExtractControllable(best.Sequence);
        var random = new Random(run.Options.Seed);
        int improvements = 0;
        var neighborhood = Move.Swap;
        for (int i = 0; i < VnsIterations && starts.Length > 1; i++)
        {
            var trial = (AbstractEvent[])starts.Clone();
            PriorityMoves.Apply(trial, random, neighborhood);
            var candidate = run.Decode(trial, run.Depth);
            if (candidate is not null && candidate.Makespan < best.Makespan)
            {
                best = candidate;
                starts = PlanningHelper.ExtractControllable(best.Sequence);
                improvements++;
                neighborhood = Move.Swap;
            }
            else
            {
                neighborhood = neighborhood switch
                {
                    Move.Swap => Move.Relocate,
                    Move.Relocate => Move.Reverse,
                    _ => Move.Swap
                };
            }
        }

        metadata["InitialMakespan"] = initial.Makespan;
        metadata["ImprovedMakespan"] = best.Makespan;
        metadata["ImprovementsCount"] = improvements;
        if (improvements > 0) return run.Result(Name, best.Sequence, metadata);

        // Preserve the original trace, including any sequential barriers used during initialization.
        double elapsed = run.Timer.Elapsed.TotalMilliseconds;
        return initial with { ElapsedMilliseconds = elapsed, NodesExplored = run.Nodes,
            Metrics = initial.Metrics is { } metrics ? metrics with { ComputationTimeMs = elapsed } : null };
    }
}
