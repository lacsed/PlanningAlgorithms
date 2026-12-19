using System;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

/// <summary>HMM seeds the invariant command orders; VNS interleaves adjacent lots.</summary>
public sealed class HmmConcatAlgorithm : IPlanningAlgorithm
{
    /// <summary>Sets the number of standard batches or integral product mixes per chunk.</summary>
    public HmmConcatAlgorithm(int chunkSize = 1)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkSize);
        ChunkSize = chunkSize;
    }

    /// <summary>Requested size of a full chunk.</summary>
    public int ChunkSize { get; }

    /// <inheritdoc/>
    public string Name => "HMM-Concat";

    /// <inheritdoc/>
    public string Description => "Interleaves HMM chunk schedules using production masks and 2-opt search.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var lsge = new LsgeEvaluator(problem, options ?? new());
        AbstractEvent[] SolveChunk(LsgeEvaluator.Batch batch)
        {
            lsge.CheckBudget();
            var settings = new PlanningOptions
            {
                ControllableFirst = true,
                UseModularSupervisors = lsge.Options.UseModularSupervisors,
                MaxTimeMs = lsge.RemainingMs,
                ParallelThreshold = lsge.Options.ParallelThreshold
            };
            try
            {
                var (word, _, nodes) = ClassicSearch.Run(ClassicMethod.HMM, problem, batch.Order, batch.Depth, settings);
                lsge.Count(nodes);
                return word;
            }
            catch (InvalidOperationException)
            {
                // Controllable-first HMM can prune every feasible prefix if waiting is mandatory.
                return lsge.Repair(batch, []).Sequence;
            }
        }

        return BatchConcatenation.Plan(lsge, Name, ChunkSize, SolveChunk, iterations: 50);
    }
}
