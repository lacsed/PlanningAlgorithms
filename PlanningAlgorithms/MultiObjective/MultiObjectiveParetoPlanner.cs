using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.MultiObjective;

/// <summary>A schedule and the two objective values measured by its timed replay.</summary>
/// <param name="Sequence">Actual firings, including uncontrollable completions.</param>
/// <param name="Makespan">Time at the target state.</param>
/// <param name="TotalEnergy">Event costs and integrated resource power.</param>
/// <param name="Trace">Replay used to measure both objectives.</param>
/// <param name="Validation">Production and supervisor checks, if requested.</param>
/// <param name="WeightAlpha">Makespan weight of the generating sweep, or 0.5 for an unweighted label.</param>
public sealed record ParetoSolution(AbstractEvent[] Sequence, float Makespan, double TotalEnergy,
    SimulationTrace Trace, ValidationResult? Validation, double WeightAlpha);

/// <summary>Distinct non-dominated outcomes in increasing makespan order and their summary statistics.</summary>
public sealed record ParetoFrontResult(IReadOnlyList<ParetoSolution> ParetoFrontier,
    ParetoSolution MinMakespanSolution, ParetoSolution MinEnergySolution, ParetoSolution KneeSolution,
    double Hypervolume, double ElapsedMilliseconds, long NodesExplored);

/// <summary>Bi-objective timed supervisor search for makespan and energy (LACSED, DEDS 2023).</summary>
/// <remarks>Prefix dominance requires identical continuations under nominal timing. The label cap
/// and optional epsilon compression are approximations; replayed outcomes are compared exactly.</remarks>
public sealed class MultiObjectiveParetoPlanner : IPlanningAlgorithm
{
    /// <summary>Preserves the original two-argument constructor for compiled callers.</summary>
    public MultiObjectiveParetoPlanner(int maxLabelsPerState, int weightedSumSweeps)
        : this(maxLabelsPerState, weightedSumSweeps, 0.0) { }

    /// <summary>Configures the label bound, optional scalarized searches and relative tolerance.</summary>
    public MultiObjectiveParetoPlanner(int maxLabelsPerState = 512, int weightedSumSweeps = 0, double epsilon = 0.0)
    {
        MaxLabelsPerState = maxLabelsPerState;
        WeightedSumSweeps = weightedSumSweeps;
        Epsilon = epsilon;
    }

    /// <summary>Maximum prefixes expanded per supervisor state per depth. Use int.MaxValue to disable trimming.</summary>
    public int MaxLabelsPerState { get; init; }

    /// <summary>Relative tolerance for merging trade-offs within one configuration. Zero is exact.</summary>
    public double Epsilon { get; init; }

    /// <summary>Additional searches with equally spaced makespan weights from zero to one.
    /// Zero disables sweeps; one uses equal weights.</summary>
    public int WeightedSumSweeps { get; init; }

    /// <inheritdoc/>
    public string Name => nameof(MultiObjectiveParetoPlanner);

    /// <inheritdoc/>
    public string Description => "Balances makespan and energy with bounded Pareto labels on the timed supervisor.";

    /// <summary>Returns the frontier member nearest to the normalized ideal point.</summary>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        var result = SolvePareto(problem, options);
        var knee = result.KneeSolution;
        var metrics = ScheduleMetricsCalculator.Compute(Name, knee.Trace, knee.Validation, result.ElapsedMilliseconds);
        return new PlanningResult(Name, knee.Sequence, knee.Makespan, knee.TotalEnergy, result.ElapsedMilliseconds,
            result.NodesExplored, metrics, knee.Validation, knee.Trace, new Dictionary<string, object>
            {
                ["ParetoFrontSize"] = result.ParetoFrontier.Count,
                ["Hypervolume"] = result.Hypervolume,
                ["MinMakespan"] = result.MinMakespanSolution.Makespan,
                ["MinEnergy"] = result.MinEnergySolution.TotalEnergy
            });
    }

    /// <summary>Searches the requested order and returns its non-dominated timed schedules.</summary>
    /// <remarks>An explicit energy profile takes precedence over the options and the problem profile.</remarks>
    /// <exception cref="InvalidOperationException">No complete schedule reached the target.</exception>
    public ParetoFrontResult SolvePareto(ISchedulingProblem problem, PlanningOptions? options = null,
        EnergyProfile? energyProfile = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaxLabelsPerState);
        ArgumentOutOfRangeException.ThrowIfNegative(WeightedSumSweeps);
        if (!double.IsFinite(Epsilon) || Epsilon < 0) throw new ArgumentOutOfRangeException(nameof(Epsilon));
        options ??= new();
        var (order, depth) = PlanningHelper.ResolveBatch(problem, options);
        var timer = Stopwatch.StartNew();
        var transitions = problem.Transitions;
        var initial = problem.InitialScheduler;
        energyProfile ??= options.EnergyProfile ?? (problem as IEnergyAwareProblem)?.EnergyProfile;
        var resources = new ResourceIndex(initial, (problem as IResourceMappedProblem)?.ResourceMap);
        // A setup ending in a controllable decision can continue drawing power while it waits
        // for another component. Allow it to start later, at a completion, even in the priority
        // search. Ordinary starts still take precedence over uncontrollable completions.
        var deferrable = initial.TimeTable.Where(row => energyProfile is not null &&
            row.Value.Any(rule => rule.end.IsControllable)).Select(row => row.Key).ToHashSet();
        long nodes = 0;

        List<Label> Search(double? alpha)
        {
            var layer = new Dictionary<AbstractState, List<Label>>
            {
                [problem.InitialState] = [new(initial, order, ImmutableStack<AbstractEvent>.Empty, [], 0)]
            };
            for (int step = 0; step < depth && layer.Count > 0; step++)
            {
                var next = new Dictionary<AbstractState, Dictionary<Continuation, List<Label>>>();
                foreach (var (state, labels) in layer)
                {
                    if (options.MaxTimeMs is int limit && timer.ElapsedMilliseconds >= limit)
                        throw new TimeoutException($"{Name} exceeded its search budget of {limit} ms.");
                    if (!transitions.TryGetValue(state, out var outgoing)) continue;
                    int tasks = checked((int)state.ActiveTasks());
                    foreach (var label in labels)
                    {
                        nodes++;
                        bool startsOnly = options.ControllableFirst && outgoing.Keys.Any(e => e.IsControllable &&
                            !deferrable.Contains(e) && label.Remaining.CanFire(e) && label.Clocks.IsEnabled(e));

                        foreach (var (e, destination) in outgoing)
                        {
                            if (e.IsControllable ? !label.Remaining.CanFire(e) : startsOnly) continue;
                            if (!label.Clocks.IsEnabled(e)) continue;
                            var remaining = e.IsControllable ? label.Remaining.Update(e) : label.Remaining;
                            if (step == depth - 1 && (!destination.Equals(problem.TargetState) || !remaining.IsEmpty))
                                continue;

                            double cost = energyProfile?.ComputeStepEnergy(e, label.Clocks[e], tasks,
                                label.Open.Select(op => op.Resource).Distinct()) ?? 0;
                            var key = new Continuation(label.Clocks.Update(e), remaining,
                                energyProfile is null ? label.Open : resources.Fire(label.Open, e));
                            if (!next.TryGetValue(destination, out var groups)) next[destination] = groups = [];
                            if (!groups.TryGetValue(key, out var front)) groups[key] = front = [];
                            Insert(front, new(key.Clocks, remaining, label.Path.Push(e), key.Open, label.Energy + cost));
                        }
                    }
                }
                layer = next.ToDictionary(pair => pair.Key, pair => SelectLayer(pair.Value.Values, alpha));
            }
            return layer.GetValueOrDefault(problem.TargetState) ?? [];
        }

        var candidates = Search(null).Select(label => (Label: label, Alpha: 0.5)).ToList();
        for (int i = 0; i < WeightedSumSweeps; i++)
        {
            double alpha = WeightedSumSweeps == 1 ? 0.5 : (double)i / (WeightedSumSweeps - 1);
            foreach (var label in Search(alpha)) candidates.Add((label, alpha));
        }
        timer.Stop();

        var solutions = new List<ParetoSolution>();
        bool sampled = options.DurationModel is not (null or DeterministicDurationModel);
        foreach (var (label, alpha) in candidates)
        {
            if (!label.Remaining.IsEmpty) continue;
            SimulationTrace trace;
            try
            {
                trace = TimedSequenceSimulator.Simulate(problem, label.Path.Reverse(), energyProfile,
                    durationModel: options.DurationModel, rng: new Random(options.Seed));
            }
            catch (InvalidOperationException) when (sampled)
            {
                // The sampled order of completions can make a nominal policy infeasible.
                continue;
            }
            if (!trace.ReachedTargetState || trace.Steps.Count != depth) continue;
            var events = trace.Steps.Select(s => s.Event).ToArray();
            var validation = options.ValidateResult
                ? SequenceValidator.Validate(problem, events, batchRestriction: order, checkTiming: !sampled)
                : null;
            solutions.Add(new(events, trace.Makespan, trace.TotalEnergy, trace, validation, alpha));
        }
        return Summarize(solutions, timer.Elapsed.TotalMilliseconds, nodes);
    }

    // The outer dictionary fixes the supervisor state. Open operations additionally guard against
    // resource maps where the clocks alone do not identify which resources are drawing power.
    private readonly record struct Continuation(Scheduler Clocks, Restriction Remaining, List<Operation> Open)
    {
        public bool Equals(Continuation other) => Clocks.ClocksEqual(other.Clocks) &&
            Remaining.Counts.Count == other.Remaining.Counts.Count &&
            Remaining.Counts.All(p => other.Remaining.Counts.TryGetValue(p.Key, out var n) && n == p.Value) &&
            Open.SequenceEqual(other.Open);

        public override int GetHashCode()
        {
            int counts = 0;
            foreach (var (e, n) in Remaining.Counts) counts ^= HashCode.Combine(e, n);
            return HashCode.Combine(Clocks.GetClockHash(), counts, Open.Count);
        }
    }

    private sealed record Label(Scheduler Clocks, Restriction Remaining, ImmutableStack<AbstractEvent> Path,
        List<Operation> Open, double Energy)
    {
        internal float Time => Clocks.ElapsedTime;
    }

    // For a fixed continuation, every suffix adds the same time and energy. Keep this staircase
    // strictly increasing in time and strictly decreasing in energy, including only one copy of ties.
    private static void Insert(List<Label> front, Label candidate)
    {
        int index = 0;
        while (index < front.Count && front[index].Time < candidate.Time) index++;
        if (index > 0 && front[index - 1].Energy <= candidate.Energy) return;
        if (index < front.Count && front[index].Time == candidate.Time && front[index].Energy <= candidate.Energy)
            return;

        int end = index;
        while (end < front.Count && front[end].Energy >= candidate.Energy) end++;
        front.RemoveRange(index, end - index);
        front.Insert(index, candidate);
    }

    private List<Label> SelectLayer(IEnumerable<List<Label>> fronts, double? alpha)
    {
        var labels = new List<Label>();
        foreach (var front in fronts)
        {
            if (alpha is double weight && front.Count > 1) SelectWeighted(front, weight);
            labels.Add(front[0]);
            for (int i = 1; i < front.Count; i++)
            {
                // The retained point is already faster; test only its relative energy excess.
                var point = front[i];
                if (Epsilon == 0 || labels[^1].Energy - point.Energy > Epsilon * Math.Abs(point.Energy))
                    labels.Add(point);
            }
        }
        if (labels.Count <= MaxLabelsPerState) return labels;

        // Capacity is a separate heuristic, never a dominance test across configurations.
        // Alternate between objective rankings to protect both extremes whenever capacity permits.
        var fastest = labels.OrderBy(l => l.Time).ThenBy(l => l.Energy).ToArray();
        var cheapest = labels.OrderBy(l => l.Energy).ThenBy(l => l.Time).ToArray();
        var retained = new HashSet<Label>(ReferenceEqualityComparer.Instance);
        for (int i = 0; retained.Count < MaxLabelsPerState; i++)
        {
            retained.Add(fastest[i]);
            if (retained.Count < MaxLabelsPerState) retained.Add(cheapest[i]);
        }
        return labels.FindAll(retained.Contains);
    }

    private static void SelectWeighted(List<Label> group, double alpha)
    {
        var fastest = group.MinBy(l => l.Time)!;
        var cheapest = group.MinBy(l => l.Energy)!;
        var best = group.MinBy(l => alpha * Normalize(l.Time, fastest.Time, cheapest.Time)
            + (1 - alpha) * Normalize(l.Energy, cheapest.Energy, fastest.Energy))!;
        group.Clear();
        group.Add(best);
    }

    private static double Normalize(double value, double min, double max) =>
        max > min ? (value - min) / (max - min) : 0;

    private static ParetoFrontResult Summarize(List<ParetoSolution> solutions, double elapsed, long nodes)
    {
        var front = new List<ParetoSolution>();
        foreach (var point in solutions.OrderBy(s => s.Makespan).ThenBy(s => s.TotalEnergy))
            if (front.Count == 0 || point.TotalEnergy < front[^1].TotalEnergy) front.Add(point);
        if (front.Count == 0) throw new InvalidOperationException("No complete Pareto schedule reached the target.");

        var fastest = front[0];
        var cheapest = front[^1];
        var knee = front.MinBy(point =>
        {
            double x = Normalize(point.Makespan, fastest.Makespan, cheapest.Makespan);
            double y = Normalize(point.TotalEnergy, cheapest.TotalEnergy, fastest.TotalEnergy);
            return x * x + y * y;
        })!;

        // Add the previously uncovered horizontal strip below each successive energy level.
        double right = 1.1 * cheapest.Makespan, top = 1.1 * fastest.TotalEnergy, area = 0;
        foreach (var point in front)
        {
            area += (right - point.Makespan) * (top - point.TotalEnergy);
            top = point.TotalEnergy;
        }
        return new(front.AsReadOnly(), fastest, cheapest, knee, area, elapsed, nodes);
    }

    private sealed record Operation(AbstractEvent Start, string Resource, HashSet<AbstractEvent> Ends);

    // Match the simulator's alternative ends, multiple resources per start, and unnamed clock rules.
    private sealed class ResourceIndex
    {
        private readonly ILookup<AbstractEvent, Operation> _starts;
        private readonly ILookup<AbstractEvent, Operation> _ends;

        internal ResourceIndex(Scheduler initial, ResourceMap? map)
        {
            var operations = map?.Operations.ToList() ?? [];
            foreach (var (start, rules) in initial.TimeTable)
                foreach (var (end, duration) in rules)
                    if (map is null || !map.ByStartEvent[start].Any(op => op.EndEvent == end))
                        operations.Add(new($"E_{start}", string.Empty, start, end, duration));

            var groups = operations.GroupBy(op => (op.StartEvent, op.ResourceName))
                .Select(g => new Operation(g.Key.StartEvent, g.Key.ResourceName, g.Select(op => op.EndEvent).ToHashSet()))
                .ToArray();
            _starts = groups.ToLookup(op => op.Start);
            _ends = groups.SelectMany(op => op.Ends.Select(end => (end, op))).ToLookup(p => p.end, p => p.op);
        }

        internal List<Operation> Fire(List<Operation> open, AbstractEvent e)
        {
            var next = new List<Operation>(open);
            foreach (var op in _ends[e]) next.Remove(op);
            next.AddRange(_starts[e]);
            return next;
        }
    }
}
