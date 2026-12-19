using System;
using System.Linq;
using System.Threading.Tasks;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

/// <summary>Supervisory control optimization over priorities of individual start occurrences.</summary>
public sealed class ScoAlgorithm : IPlanningAlgorithm
{
    /// <summary>Sets the number of independent search trials after the initial dispatch.</summary>
    public ScoAlgorithm(int iterations = 80)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(iterations);
        Iterations = iterations;
    }

    /// <summary>Number of randomized trials.</summary>
    public int Iterations { get; }

    /// <inheritdoc/>
    public string Name => "SCO";

    /// <inheritdoc/>
    public string Description => "Searches start priorities and timed deferrals with independent seeded restarts.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var lsge = new LsgeEvaluator(problem, options ?? new());
        return lsge.Result(Name, Optimize(lsge, lsge.Demand), new() { [nameof(Iterations)] = Iterations });
    }

    internal Schedule Optimize(LsgeEvaluator lsge, LsgeEvaluator.Batch batch)
    {
        var counts = batch.Order.Counts.Where(p => p.Key.IsControllable && p.Value > 0)
            .OrderBy(p => p.Key.ToString(), StringComparer.Ordinal).ToArray();
        if (counts.Length == 0) return lsge.Repair(batch, []);
        int copies = counts.Select(p => checked((int)p.Value)).Aggregate(BatchConcatenation.Gcd);
        var unit = counts.SelectMany(p => Enumerable.Repeat(p.Key, (int)p.Value / copies)).ToArray();
        var initial = Enumerable.Repeat(unit, copies).SelectMany(x => x).ToArray();
        var best = lsge.Evaluate(batch, initial, Dispatch.Available);
        if (Iterations == 0 || initial.Length < 2) return best ?? lsge.Repair(batch, initial);

        // Periodic permutations preserve the mix from cycle to cycle; unrestricted ones
        // explore non-periodic orders. Start from both, then vary individual occurrences.
        var trials = new Schedule?[Iterations];
        void Restart(int index)
        {
            var rng = new Random(unchecked(lsge.Options.Seed + 104729 * (index + 1)));
            var order = (AbstractEvent[])initial.Clone();
            if (index % 3 == 2) rng.Shuffle(order);
            else
            {
                rng.Shuffle(order.AsSpan(0, unit.Length));
                for (int offset = unit.Length; offset < order.Length; offset += unit.Length)
                    Array.Copy(order, 0, order, offset, unit.Length);
            }

            var local = lsge.Evaluate(batch, order, Dispatch.Available);
            // Pair the sampled priorities with their reverse so a repeated conflict is
            // explored from both sides even when there are few independent restarts.
            var opposite = lsge.Evaluate(batch, Enumerable.Reverse(order).ToArray(), Dispatch.Available);
            if (opposite is not null && (local is null || opposite.Makespan < local.Makespan)) local = opposite;
            for (int move = 0; move < 6; move++)
            {
                var trial = move == 0 ? order : local?.Starts ?? (AbstractEvent[])order.Clone();
                if (move != 0) Neighborhoods.Shake(trial, rng, move % 3, 1);
                var candidate = lsge.Evaluate(batch, trial, (Dispatch)((move + 1) % 3));
                if (candidate is not null && (local is null || candidate.Makespan < local.Makespan))
                    local = candidate;
            }
            trials[index] = local;
        }

        try
        {
            Parallel.For(0, Iterations, Restart);
        }
        catch (AggregateException ex) when (ex.Flatten().InnerExceptions.All(e => e is TimeoutException))
        {
            throw new TimeoutException("SCO exceeded the search time budget.", ex);
        }
        // A fixed reduction order also makes equal-cost solutions reproducible.
        foreach (var result in trials)
            if (result is not null && (best is null || result.Makespan < best.Makespan)) best = result;
        if (best is null) return lsge.Repair(batch, initial);
        // Left-shift the repaired order, retaining waits if they helped.
        var compact = lsge.Evaluate(batch, best.Starts, Dispatch.Available);
        return compact is not null && compact.Makespan < best.Makespan ? compact : best;
    }
}
