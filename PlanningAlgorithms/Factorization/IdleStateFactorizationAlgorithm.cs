using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Abstraction;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Factorization;

/// <summary>Factors a production word at symmetrically reachable idle states (Bravo, Pena, Alves
/// and Takahashi, IFAC 2018).</summary>
/// <remarks>
/// Each factor is optimized under nominal timing. Exact concatenation requires a marked, idle
/// boundary after every nonfinal factor. It need not be globally optimal without that constraint.
/// For a named order the unit is its smallest integral product mix, obtained by dividing by the GCD.
/// </remarks>
public sealed class IdleStateFactorizationAlgorithm : IPlanningAlgorithm
{
    private readonly int _factorBatchSize;
    private readonly bool _searchBestFactor;
    private readonly int _maxFactor;

    /// <summary>Configures the factor sizes and the optional pipelined dispatch.</summary>
    /// <param name="factorBatchSize">Preferred number of units per factor, capped at the order size.</param>
    /// <param name="allowOverlap">Try dispatching the next factor's starts before draining completions.</param>
    /// <param name="searchBestFactor">Compare all feasible sizes through <paramref name="maxFactor"/>.</param>
    /// <param name="maxFactor">Largest size to compare when optimizing.</param>
    public IdleStateFactorizationAlgorithm(int factorBatchSize = 1, bool allowOverlap = true,
        bool searchBestFactor = false, int maxFactor = 4)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(factorBatchSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxFactor);
        _factorBatchSize = factorBatchSize;
        AllowOverlap = allowOverlap;
        _searchBestFactor = searchBestFactor;
        _maxFactor = maxFactor;
    }

    /// <summary>Whether adjacent factors may run concurrently. Disable for strict idle barriers.</summary>
    public bool AllowOverlap { get; init; }

    /// <inheritdoc/>
    public string Name => nameof(IdleStateFactorizationAlgorithm);

    /// <inheritdoc/>
    public string Description => "Plans a repeating idle-to-idle production word and its residual order.";

    /// <summary>Finds marked, zero-task states on paths from the initial state to the target.</summary>
    /// <remarks>Reachability is structural. The factor search separately checks clocks and batch counts.</remarks>
    public IReadOnlyList<AbstractState> FindSymmetricallyReachableIdleStates(ISchedulingProblem problem)
    {
        ArgumentNullException.ThrowIfNull(problem);
        return MakespanPreservingAbstraction.LiveStates(problem.Transitions, problem.InitialState, problem.TargetState)
            .Where(s => s.IsMarked && s.ActiveTasks() == 0).ToArray();
    }

    private sealed record Candidate(int Size, int Copies, int Remainder, int FactorDepth,
        float FactorTime, AbstractEvent[] Sequence, float Makespan, AbstractEvent[]? Pipeline = null);

    /// <summary>Plans <c>N = q k + r</c>, preferring the smallest factor on a makespan tie.</summary>
    /// <remarks>If no tested word repeats safely, the whole order is searched as a single factor.</remarks>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        options ??= new();
        var (order, depth) = PlanningHelper.ResolveBatch(problem, options);
        int units = options.ProductBatch?.Values.Aggregate(0, Gcd) ?? options.Products;
        var timer = Stopwatch.StartNew();
        var idle = FindSymmetricallyReachableIdleStates(problem).ToHashSet();
        var search = new TimedFrontier(problem, options, timer);
        long stitchingNodes = 0;
        var transitions = problem.Transitions;
        var initial = problem.InitialScheduler;
        bool sampled = options.DurationModel is not (null or DeterministicDurationModel);

        (Restriction Order, int Depth) Batch(int size)
        {
            if (size == units) return (order, depth);
            var named = options.ProductBatch?.ToDictionary(p => p.Key, p => p.Value / units * size);
            return PlanningHelper.ResolveBatch(problem, new() { Products = size, ProductBatch = named });
        }

        Candidate? best = null;
        void Consider(Candidate candidate)
        {
            if (best is null || candidate.Makespan < best.Makespan) best = candidate;
        }

        void TrySize(int size)
        {
            int copies = Math.DivRem(units, size, out int remainder);
            var factor = Batch(size);
            var tail = remainder == 0 ? default : Batch(remainder);
            if ((long)copies * factor.Depth + tail.Depth != depth) return;
            bool single = copies == 1 && remainder == 0;
            // The sampled simulator starts a fresh dispatch at each barrier. Only split at reset points.
            bool Boundary(AbstractState s) => idle.Contains(s) && (!sampled || s.Equals(problem.InitialState));
            var factors = search.Find(problem.InitialState, initial, factor.Order, factor.Depth,
                s => single ? s.Equals(problem.TargetState) : Boundary(s));
            foreach (var path in factors)
            {
                if (sampled && !single && initial.ActiveClocks.Any(p => path.Clocks[p.Key] != p.Value)) continue;
                var word = path.Sequence();
                var state = path.State;
                var clocks = path.Clocks;
                // An idle marking need not be the initial state. Never reset the supervisor or clocks.
                bool Repeat()
                {
                    for (int copy = 1; copy < copies; copy++)
                    {
                        search.CheckBudget();
                        foreach (var e in word)
                        {
                            if (!transitions.TryGetValue(state, out var row) || !row.TryGetValue(e, out var next) ||
                                !clocks.IsEnabled(e)) return false;
                            state = next;
                            clocks = clocks.Update(e);
                        }
                        if ((copy + 1 < copies || remainder != 0) && !Boundary(state)) return false;
                    }
                    return true;
                }
                if (!Repeat()) continue;

                AbstractEvent[] suffix = [];
                if (remainder > 0)
                {
                    var finish = search.Find(state, clocks, tail.Order!, tail.Depth,
                        s => s.Equals(problem.TargetState)).FirstOrDefault();
                    if (finish is null) continue;
                    suffix = finish.Sequence();
                    clocks = finish.Clocks;
                }
                else if (!state.Equals(problem.TargetState)) continue;

                var sequence = new AbstractEvent[depth];
                for (int i = 0; i < copies; i++) word.CopyTo(sequence, i * word.Length);
                suffix.CopyTo(sequence, copies * word.Length);
                // Custom recipes need not scale linearly. Check the whole order before accepting a split.
                var produced = new Restriction(sequence, onlyControllable: true);
                if (produced.Counts.Keys.Union(order.Counts.Keys).Any(e => e.IsControllable && produced[e] != order[e]))
                    continue;

                var exact = new Candidate(size, copies, remainder, factor.Depth,
                    path.Clocks.ElapsedTime - initial.ElapsedTime, sequence, clocks.ElapsedTime);
                Consider(exact);
                if (AllowOverlap && !single)
                    Consider(TryOverlap(problem, exact, order, search, ref stitchingNodes));
            }
        }

        if (units == 0 && depth == 0 && problem.InitialState.Equals(problem.TargetState))
            best = new Candidate(_factorBatchSize, 0, 0, 0, 0, [], initial.ElapsedTime);
        else if (units > 0)
        {
            int first = _searchBestFactor ? 1 : Math.Min(units, _factorBatchSize);
            int last = _searchBestFactor ? Math.Min(units, _maxFactor) : units;
            for (int k = first; k <= last; k++)
            {
                TrySize(k);
                if (best is not null && !_searchBestFactor) break;
            }
            if (best is null && last < units) TrySize(units);
        }
        if (best is null) throw new InvalidOperationException("No admissible factorization fulfills the order.");

        var metadata = new Dictionary<string, object>
        {
            ["FactorSize"] = best.Size, ["Quotients"] = best.Copies, ["Remainder"] = best.Remainder,
            ["IdleStateCount"] = idle.Count, ["SingleFactorMakespan"] = best.FactorTime,
            ["OverlapUsed"] = best.Pipeline is not null
        };
        double elapsed = timer.Elapsed.TotalMilliseconds;
        long nodes = search.NodesExplored + stitchingNodes;
        if (sampled && best.Pipeline is not null)
        {
            try
            {
                var pipeline = PlanningHelper.BuildResult(Name, problem, best.Pipeline, elapsed,
                    nodes, options, metadata, order);
                if (pipeline.Trace?.ReachedTargetState == true && pipeline.Validation is not { IsValid: false })
                    return pipeline;
            }
            catch (InvalidOperationException)
            {
                // The sampled completion order may make a nominally admissible overlap impossible.
            }
            metadata["OverlapUsed"] = false;
        }
        var result = sampled && best.FactorDepth > 0 && best.FactorDepth < depth
            ? ReplayAtBarriers(problem, best, options, order, elapsed, nodes, metadata)
            : PlanningHelper.BuildResult(Name, problem, best.Pipeline ?? best.Sequence, elapsed,
                nodes, options, metadata, order);
        if (result.Trace?.ReachedTargetState != true || result.Validation is { IsValid: false })
            throw new InvalidOperationException("The factorized schedule failed concrete replay.");
        return result;
    }

    // A cursor for each start label identifies its next unused occurrence in the idle word.
    // Different offsets can converge; only the earliest arrival at identical clocks and cursors matters.
    private readonly record struct StitchKey(AbstractState State, Scheduler Clocks, int[] Cursors)
    {
        public bool Equals(StitchKey other) => State.Equals(other.State) && Clocks.ClocksEqual(other.Clocks)
            && Cursors.AsSpan().SequenceEqual(other.Cursors);

        public override int GetHashCode()
        {
            var hash = new HashCode();
            hash.Add(State);
            hash.Add(Clocks.GetClockHash());
            foreach (int cursor in Cursors) hash.Add(cursor);
            return hash.ToHashCode();
        }
    }

    private sealed record Stitch(StitchKey Key, ImmutableStack<AbstractEvent> Path, int Started);

    private static Candidate TryOverlap(ISchedulingProblem problem, Candidate exact, Restriction order,
        TimedFrontier search, ref long nodes)
    {
        var starts = PlanningHelper.ExtractControllable(exact.Sequence);
        int width = exact.Sequence.Take(exact.FactorDepth).Count(e => e.IsControllable);
        var groups = starts.Select((e, i) => (e, i)).GroupBy(p => p.e, p => p.i).ToArray();
        var labels = groups.Select((g, i) => (g.Key, i)).ToDictionary(p => p.Key, p => p.i);
        var positions = groups.Select(g => g.ToArray()).ToArray();
        var rows = problem.Transitions;
        var best = exact;

        // Offset zero redispatches the original starts. Larger windows also allow starts
        // from the next word to pass blocked starts, but never to exceed their total count.
        foreach (int offset in new[] { 0, width / 2, width }.Distinct())
        {
            var root = new StitchKey(problem.InitialState, problem.InitialScheduler, new int[labels.Count]);
            Stitch[] layer = [new(root, ImmutableStack<AbstractEvent>.Empty, 0)];
            for (int step = 0; step < exact.Sequence.Length && layer.Length != 0; step++)
            {
                search.CheckBudget();
                var next = new Dictionary<StitchKey, Stitch>();
                foreach (var node in layer)
                {
                    nodes++;
                    var (state, clocks, cursors) = node.Key;
                    if (!rows.TryGetValue(state, out var row)) continue;
                    foreach (var (e, dest) in row)
                    {
                        if (!clocks.IsEnabled(e) || clocks.ElapsedTime + clocks[e] >= best.Makespan) continue;
                        var updated = cursors;
                        if (e.IsControllable)
                        {
                            if (!labels.TryGetValue(e, out int label) || cursors[label] == positions[label].Length ||
                                positions[label][cursors[label]] > node.Started + offset) continue;
                            updated = (int[])cursors.Clone();
                            updated[label]++;
                        }
                        int started = node.Started + (e.IsControllable ? 1 : 0);
                        int left = exact.Sequence.Length - step - 1;
                        if (starts.Length - started > left || (left == 0 && !dest.Equals(problem.TargetState)))
                            continue;
                        var key = new StitchKey(dest, clocks.Update(e), updated);
                        if (next.TryGetValue(key, out var old) && old.Key.Clocks.ElapsedTime <= key.Clocks.ElapsedTime)
                            continue;
                        next[key] = new(key, node.Path.Push(e), started);
                    }
                }
                // Retain waiting branches as well: the earliest injection can block a later completion.
                layer = next.Values.OrderBy(n => n.Key.Clocks.ElapsedTime).ThenByDescending(n => n.Started)
                    .Take(offset == 0 ? 8 : 96).ToArray();
            }
            foreach (var node in layer)
            {
                var events = node.Path.Reverse().ToArray();
                if (!SequenceValidator.Validate(problem, events, batchRestriction: order, checkTiming: true).IsValid)
                    continue;
                best = exact with { Pipeline = events, Makespan = node.Key.Clocks.ElapsedTime };
                break;
            }
        }
        return best;
    }

    // Stochastic replay treats the starts as a policy and would otherwise overlap adjacent words.
    // Drain each factor separately, retaining one random stream and one cumulative timeline.
    private PlanningResult ReplayAtBarriers(ISchedulingProblem problem, Candidate plan, PlanningOptions options,
        Restriction order, double elapsed, long nodes, IReadOnlyDictionary<string, object> metadata)
    {
        var rng = new Random(options.Seed);
        var steps = new List<SimulationStep>(plan.Sequence.Length);
        var activities = new List<ResourceActivity>();
        float offset = 0;
        double energy = 0;
        SimulationTrace trace;
        int index = 0;
        do
        {
            int end = Math.Min(index + plan.FactorDepth, plan.Sequence.Length);
            var target = end == plan.Sequence.Length ? problem.TargetState : problem.InitialState;
            trace = TimedSequenceSimulator.Simulate(problem, plan.Sequence[index..end],
                energyProfile: options.EnergyProfile, durationModel: options.DurationModel, rng: rng, targetState: target);
            if (!trace.ReachedTargetState || trace.Steps.Count != end - index)
                throw new InvalidOperationException("Sampled dispatch failed to complete a factor at its boundary.");
            foreach (var step in trace.Steps)
                steps.Add(step with { Index = steps.Count, StartTime = step.StartTime + offset,
                    EndTime = step.EndTime + offset, CumulativeEnergy = step.CumulativeEnergy + energy });
            foreach (var task in trace.Activities)
                activities.Add(task with { StartTime = task.StartTime + offset, EndTime = task.EndTime + offset });
            offset += trace.Makespan - problem.InitialScheduler.ElapsedTime;
            energy += trace.TotalEnergy;
            index = end;
        } while (index < plan.Sequence.Length);

        trace = trace with { Steps = steps.AsReadOnly(), Activities = activities.AsReadOnly(),
            Makespan = steps[^1].EndTime, TotalEnergy = energy };
        var sequence = steps.Select(s => s.Event).ToArray();
        var validation = options.ValidateResult ? SequenceValidator.Validate(problem, sequence, batchRestriction: order) : null;
        var metrics = ScheduleMetricsCalculator.Compute(Name, trace, validation, elapsed);
        return new PlanningResult(Name, sequence, trace.Makespan, energy, elapsed, nodes, metrics, validation, trace, metadata);
    }

    private static int Gcd(int x, int y)
    {
        while (y != 0) (x, y) = (y, x % y);
        return x;
    }
}
