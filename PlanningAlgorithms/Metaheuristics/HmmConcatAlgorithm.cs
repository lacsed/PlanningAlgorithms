using System;
using System.Collections.Generic;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

/// <summary>HMM-Concat: solves each distinct chunk size once and dispatches its starts in order.</summary>
/// <remarks>Completions may cross chunk boundaries. If ordered dispatch cannot finish the order,
/// the complete HMM words are replayed with a target-state barrier between chunks.</remarks>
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
    public string Description => "Pipelines repeated controllable-first HMM schedules and a residual order.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var run = new SupervisorSearch(problem, options ?? new());
        AbstractEvent[] SolveChunk(Restriction order, int depth)
        {
            run.CheckBudget();
            var settings = new PlanningOptions
            {
                ControllableFirst = true,
                ParallelThreshold = run.Options.ParallelThreshold,
                MaxTimeMs = run.Options.MaxTimeMs - (int)run.Timer.ElapsedMilliseconds
            };
            var (sequence, _, nodes) = ClassicSearch.Run(ClassicMethod.HMM, problem, order, depth, settings);
            run.Nodes += nodes;
            return sequence;
        }

        return BatchConcatenation.Plan(run, Name, ChunkSize, SolveChunk, new());
    }
}

/// <summary>Builds a repeated word and a possible tail, preserving the requested recipe proportions.</summary>
internal static class BatchConcatenation
{
    internal static PlanningResult Plan(SupervisorSearch run, string name, int chunkSize,
        Func<Restriction, int, AbstractEvent[]> solve, Dictionary<string, object> metadata)
    {
        var named = run.Options.ProductBatch;
        int units = named?.Values.Aggregate(0, Gcd) ?? run.Options.Products;
        int copies = Math.DivRem(units, chunkSize, out int remainder);
        metadata["ChunkSize"] = chunkSize;
        metadata["FullChunks"] = copies;
        metadata["Remainder"] = remainder;
        metadata["UsedPipelinedConcatenation"] = false;

        AbstractEvent[] Chunk(int size)
        {
            if (size == 0) return [];
            if (size == units) return solve(run.Order, run.Depth);
            var (order, depth) = PlanningHelper.ResolveBatch(run.Problem, new()
            {
                Products = size,
                ProductBatch = named?.ToDictionary(p => p.Key, p => p.Value / units * size)
            });
            return solve(order, depth);
        }

        var full = copies == 0 ? [] : Chunk(chunkSize);
        var tail = Chunk(remainder);
        var sequence = Enumerable.Repeat(full, copies).SelectMany(word => word).Concat(tail).ToArray();
        var produced = new Restriction(sequence, onlyControllable: true);
        if (sequence.Length != run.Depth || produced.Counts.Keys.Union(run.Order.Counts.Keys)
            .Any(e => e.IsControllable && produced[e] != run.Order[e]))
            throw new InvalidOperationException("The chunk recipes do not add up to the requested order.");

        bool multiple = copies > 1 || (copies == 1 && remainder > 0);
        bool sampled = run.Options.DurationModel is not (null or DeterministicDurationModel);
        if (sequence.Length == 0) return run.Result(name, sequence, metadata);
        run.CheckBudget();
        if (multiple)
        {
            try
            {
                // Automatic replay consumes only the starts, waiting for the next one when blocked.
                var pipeline = run.Result(name, sequence, metadata, pipeline: true);
                metadata["UsedPipelinedConcatenation"] = true;
                return pipeline;
            }
            catch (InvalidOperationException)
            {
                // Overlap can disable a later completion. Restart with the original complete words.
            }
        }

        PlanningResult result;
        try
        {
            result = run.Result(name, sequence, metadata, preserveWaits: sampled);
        }
        catch (InvalidOperationException) when (sampled)
        {
            // New duration draws may change the order of completions within a chunk.
            return SampleSequentially(run, name, metadata, full, copies, tail);
        }
        if (!multiple) return result;
        var state = run.Problem.InitialState;
        var transitions = run.Problem.Transitions;
        foreach (var word in Enumerable.Repeat(full, copies).Append(tail))
        {
            foreach (var e in word) state = transitions[state][e];
            if (!state.Equals(run.Problem.TargetState))
                throw new InvalidOperationException("A sequential chunk failed to reach the target.");
        }
        return result;
    }

    // Stochastic replay always redispatches starts, even for explicit words. Simulate each chunk
    // separately at a reset boundary so the simulator cannot silently pipeline the fallback again.
    private static PlanningResult SampleSequentially(SupervisorSearch run, string name,
        Dictionary<string, object> metadata, AbstractEvent[] full, int copies, AbstractEvent[] tail)
    {
        var problem = run.Problem;
        if (!problem.InitialState.Equals(problem.TargetState))
            throw new InvalidOperationException("Sampled chunks require a repeatable target state.");
        var rng = new Random(run.Options.Seed);
        var events = new List<AbstractEvent>(run.Depth);
        foreach (var word in Enumerable.Repeat(full, copies).Append(tail))
        {
            if (word.Length == 0) continue;
            var chunk = TimedSequenceSimulator.Simulate(problem, word, energyProfile: run.Options.EnergyProfile,
                durationModel: run.Options.DurationModel, rng: rng);
            if (!chunk.ReachedTargetState || !chunk.ReachedMarkedState || chunk.Steps.Count != word.Length)
                throw new InvalidOperationException("A sampled chunk failed to complete at the target.");
            events.AddRange(chunk.Steps.Select(step => step.Event));
        }
        // Replay on one continuous clock to check the joins and retain cumulative resource history.
        return run.Result(name, events.ToArray(), metadata, preserveWaits: true);
    }

    private static int Gcd(int a, int b)
    {
        while (b != 0) (a, b) = (b, a % b);
        return a;
    }
}
