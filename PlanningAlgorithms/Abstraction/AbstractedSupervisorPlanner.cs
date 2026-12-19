using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Abstraction;

/// <summary>Searches a makespan-preserving quotient and verifies the winning word on the concrete supervisor.</summary>
public sealed class AbstractedSupervisorPlanner : IPlanningAlgorithm
{
    private readonly HashSet<AbstractEvent>? _reworkEvents;
    private readonly int _maxReworkDepth;

    /// <summary>Configures the path-wide budget for designated rework events.</summary>
    /// <param name="reworkEvents">Labels counted as rework. Controllable starts still require a batch allowance.</param>
    /// <param name="maxReworkDepth">Maximum number of rework firings, including those within nominal depth.</param>
    public AbstractedSupervisorPlanner(ISet<AbstractEvent>? reworkEvents = null, int maxReworkDepth = 3)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxReworkDepth);
        _reworkEvents = reworkEvents?.ToHashSet();
        _maxReworkDepth = maxReworkDepth;
    }

    /// <inheritdoc/>
    public string Name => nameof(AbstractedSupervisorPlanner);

    /// <inheritdoc/>
    public string Description => "Searches the natural observer with timed concrete witnesses and bounded rework.";

    /// <summary>Returns a timed concrete witness of a projected production word.</summary>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        options ??= new();
        var (order, depth) = PlanningHelper.ResolveBatch(problem, options);
        var timer = Stopwatch.StartNew();
        var clocks = problem.InitialScheduler;
        var graph = MakespanPreservingAbstraction.Create(problem, _reworkEvents, _maxReworkDepth, clocks);
        var search = new TimedFrontier(problem, options, timer, graph);
        var target = problem.TargetState;
        var best = search.Find(problem.InitialState, clocks, order, depth, target.Equals)
            .FirstOrDefault() ?? throw new InvalidOperationException("No timed lift fulfills the production order.");
        // Keep the exact witness: greedily redispatching just the starts can change the
        // result at simultaneous deadlines and can even choose a different rework outcome.
        var sequence = best.Sequence();
        var report = graph.Report;
        var metadata = new Dictionary<string, object>
        {
            [nameof(AbstractionReport)] = report,
            [nameof(report.OriginalStates)] = report.OriginalStates,
            [nameof(report.AbstractedStates)] = report.AbstractedStates,
            [nameof(report.StateReductionPercent)] = report.StateReductionPercent,
            [nameof(report.OriginalTransitions)] = report.OriginalTransitions,
            [nameof(report.AbstractedTransitions)] = report.AbstractedTransitions,
            [nameof(graph.ObserverPropertySatisfied)] = graph.ObserverPropertySatisfied
        };
        var result = PlanningHelper.BuildResult(Name, problem, sequence, timer.Elapsed.TotalMilliseconds,
            search.NodesExplored, options, metadata, order);
        // Sampled replay may change the order of the uncontrollable firings.
        graph.CheckPath(result.Sequence);
        if (result.Trace?.ReachedTargetState != true || result.Validation is { IsValid: false })
            throw new InvalidOperationException("The lifted schedule failed concrete validation.");
        return result;
    }
}

/// <summary>Layered timed search shared by observer planning and concrete idle-to-idle factors.</summary>
internal sealed class TimedFrontier
{
    private readonly PlanningOptions _options;
    private readonly Stopwatch _timer;
    private readonly AbstractedSupervisor? _graph;
    private readonly Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> _rows;

    internal TimedFrontier(ISchedulingProblem problem, PlanningOptions options, Stopwatch timer,
        AbstractedSupervisor? graph = null)
    {
        _options = options;
        _timer = timer;
        _graph = graph;
        _rows = problem.Transitions;
    }

    internal long NodesExplored { get; private set; }

    internal sealed record Node(AbstractState State, Scheduler Clocks, Restriction Remaining,
        int Rework, ImmutableStack<AbstractEvent> Path, int Position = 0)
    {
        internal AbstractEvent[] Sequence()
        {
            var events = Path.ToArray();
            Array.Reverse(events);
            return events;
        }
    }

    // A supplied projected word has no concrete depth. Dijkstra on its product with
    // the timed supervisor handles ties, trailing completions and hidden cycles.
    internal static AbstractEvent[] Lift(ISchedulingProblem problem, AbstractedSupervisor graph,
        AbstractEvent[] word, bool terminate, bool startsOnly = false)
    {
        var rows = problem.Transitions;
        var target = problem.TargetState;
        var initial = new Node(problem.InitialState, problem.InitialScheduler, new Restriction(word, true),
            0, ImmutableStack<AbstractEvent>.Empty);
        var queue = new PriorityQueue<Node, float>();
        var visited = new HashSet<Node>(Configuration.Instance);
        queue.Enqueue(initial, initial.Clocks.ElapsedTime);
        while (queue.TryDequeue(out var node, out _))
        {
            if (!visited.Add(node)) continue;
            if (node.Position == word.Length && (!terminate || node.State.Equals(target))) return node.Sequence();
            if (!rows.TryGetValue(node.State, out var row)) continue;
            foreach (var (e, next) in row)
            {
                bool visible = startsOnly ? e.IsControllable : graph.Visible(e);
                if (visible && (node.Position == word.Length || !word[node.Position].Equals(e))) continue;
                if (!graph.RepresentativeOf.ContainsKey(next) || !node.Clocks.IsEnabled(e)) continue;
                int rework = node.Rework + (graph.ReworkEvents.Contains(e) ? 1 : 0);
                if (rework > graph.MaxReworkDepth) continue;
                var clocks = node.Clocks.Update(e);
                queue.Enqueue(new Node(next, clocks, node.Remaining, rework, node.Path.Push(e),
                    node.Position + (visible ? 1 : 0)), clocks.ElapsedTime);
            }
        }
        throw new InvalidOperationException("The projected word has no timed lift within the rework budget.");
    }

    internal void CheckBudget()
    {
        if (_options.MaxTimeMs is int limit && _timer.ElapsedMilliseconds >= limit)
            throw new TimeoutException($"Timed frontier search exceeded its budget of {limit} ms.");
    }

    internal List<Node> Find(AbstractState start, Scheduler clocks, Restriction order, int depth,
        Func<AbstractState, bool> goal)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(depth);
        var initial = new Node(start, clocks, order, 0, ImmutableStack<AbstractEvent>.Empty);
        if (_graph is { IndependentCompletions: true }) return Dispatch(_graph, initial, depth, goal);
        var solutions = Run(initial, depth, goal, _options.ControllableFirst);
        // Immediate starts give an incumbent, not an optimality certificate. An
        // idle interval can free a resource for a more critical start. Concrete
        // factorization retains its own controllable-first boundary semantics.
        if (_options.ControllableFirst && (solutions.Count == 0 || _graph is not null))
        {
            float bound = solutions.Count == 0 ? float.PositiveInfinity : solutions.Min(n => n.Clocks.ElapsedTime);
            solutions.AddRange(Run(initial, depth, goal, false, bound));
        }
        return solutions.OrderBy(n => n.Clocks.ElapsedTime).ToList();
    }

    // Lower bound on visible events still needed. Discard edges requiring a product
    // absent from the order. Hidden completions are free only in this relaxation.
    private static Dictionary<AbstractState, int> Distances(AbstractedSupervisor graph, Restriction order)
    {
        var reverse = new Dictionary<AbstractState, List<AbstractState>>();
        foreach (var (from, row) in graph.Transitions)
            foreach (var (e, to) in row)
            {
                if (e.IsControllable && !order.CanFire(e)) continue;
                if (!reverse.TryGetValue(to, out var list)) reverse.Add(to, list = []);
                list.Add(from);
            }
        var distance = new Dictionary<AbstractState, int> { [graph.TargetState] = 0 };
        var queue = new Queue<AbstractState>();
        queue.Enqueue(graph.TargetState);
        while (queue.TryDequeue(out var state))
        {
            if (!reverse.TryGetValue(state, out var predecessors)) continue;
            int d = distance[state] + 1;
            foreach (var p in predecessors)
                if (distance.TryAdd(p, d)) queue.Enqueue(p);
        }
        return distance;
    }

    // One layer per observable start. Each branch chooses its *next* start
    // before dispatch, so waiting for a critical operation is still an option
    // when another operation could start now. Keep concrete clocks and history.
    private List<Node> Dispatch(AbstractedSupervisor graph, Node initial, int depth, Func<AbstractState, bool> goal)
    {
        var distance = Distances(graph, initial.Remaining);
        var frontier = new Dictionary<Node, List<Node>>(Configuration.Discrete) { [initial] = [initial] };
        Node? best = null;
        while (frontier.Count != 0)
        {
            var next = new Dictionary<Node, List<Node>>(Configuration.Discrete);
            foreach (var group in frontier.Values)
            foreach (var node in group)
            {
                CheckBudget();
                NodesExplored++;
                var state = graph.RepresentativeOf[node.State];
                if (node.Remaining.IsEmpty)
                {
                    if (state.Equals(graph.TargetState)) Fire(null);
                    continue;
                }
                uint remaining = node.Remaining.TotalRemaining;
                foreach (var (e, to) in graph.Transitions[state])
                    if (node.Remaining.CanFire(e) && distance.TryGetValue(to, out int d) && d < remaining)
                        Fire(e);

                void Fire(AbstractEvent? start)
                {
                    var member = node.State;
                    var clocks = node.Clocks;
                    var path = node.Path;
                    int step = node.Position;
                    while (step < depth)
                    {
                        if (!_rows.TryGetValue(member, out var row)) return;
                        if (start is not null && clocks.IsEnabled(start) && row.TryGetValue(start, out var dest) &&
                            graph.RepresentativeOf.ContainsKey(dest))
                        {
                            var candidate = new Node(dest, clocks.Update(start), node.Remaining.Update(start),
                                0, path.Push(start), step + 1);
                            if (!next.TryGetValue(candidate, out var labels)) next.Add(candidate, labels = []);
                            for (int i = labels.Count - 1; i >= 0; --i)
                            {
                                if (NoLater(labels[i].Clocks, candidate.Clocks)) return;
                                if (NoLater(candidate.Clocks, labels[i].Clocks)) labels.RemoveAt(i);
                            }
                            labels.Add(candidate);
                            return;
                        }
                        AbstractEvent? completion = null;
                        foreach (var e in row.Keys)
                            if (!e.IsControllable && clocks.IsEnabled(e))
                            {
                                completion = e;
                                break;
                            }
                        if (completion is null) return;
                        clocks = clocks.Update(completion);
                        member = row[completion];
                        path = path.Push(completion);
                        step++;
                    }
                    if (start is null && goal(member) && (best is null || clocks.ElapsedTime < best.Clocks.ElapsedTime))
                        best = new Node(member, clocks, node.Remaining, 0, path, step);
                }
            }
            frontier = next;
        }
        return best is null ? [] : [best];
    }

    // Under the checked diamond and clock conditions, an earlier absolute
    // release of every event can only advance the same remaining start word.
    private static bool NoLater(Scheduler a, Scheduler b)
    {
        if (a.ElapsedTime > b.ElapsedTime) return false;
        foreach (var (e, time) in b.ActiveClocks)
            if (float.IsFinite(time) && a.ElapsedTime + a[e] > b.ElapsedTime + time) return false;
        return true;
    }

    private List<Node> Run(Node initial, int depth, Func<AbstractState, bool> goal, bool controllableFirst,
        float bound = float.PositiveInfinity)
    {
        var solutions = new List<Node>();
        var frontier = new Dictionary<Node, Node>(Configuration.Instance) { [initial] = initial };
        var graph = _graph;
        var distances = graph is null ? null : Distances(graph, initial.Remaining);
        int limit = graph is { ReworkEvents.Count: > 0 } ? graph.MaxReworkDepth : 0;
        // Count actual firings. One excursion can span a full concrete simple cycle.
        long cycle = graph?.RepresentativeOf.Count ?? 0;
        long maxDepth = depth + cycle * limit;
        for (long step = 0; frontier.Count > 0; step++)
        {
            var next = new Dictionary<Node, Node>(Configuration.Instance);
            foreach (var node in frontier.Values)
            {
                CheckBudget();
                if (node.Clocks.ElapsedTime >= bound) continue;
                if (step >= depth && node.Remaining.IsEmpty && goal(node.State))
                {
                    solutions.Add(node);
                    if (graph is not null) bound = node.Clocks.ElapsedTime;
                    continue;
                }
                if (step == maxDepth || !_rows.TryGetValue(node.State, out var concrete)) continue;
                NodesExplored++;
                bool started = false;
                void Advance(AbstractEvent e, AbstractState destination)
                {
                    bool rework = graph?.ReworkEvents.Contains(e) == true;
                    if (rework ? node.Rework >= limit : step >= depth + cycle * node.Rework) return;
                    if (!node.Clocks.IsEnabled(e) || (e.IsControllable && !node.Remaining.CanFire(e))) return;
                    if (node.Clocks.ElapsedTime + node.Clocks[e] >= bound) return;
                    started |= e.IsControllable;
                    var candidate = new Node(destination, node.Clocks.Update(e),
                        e.IsControllable ? node.Remaining.Update(e) : node.Remaining,
                        node.Rework + (rework ? 1 : 0), node.Path.Push(e));
                    if (!next.TryGetValue(candidate, out var other) || candidate.Clocks.ElapsedTime < other.Clocks.ElapsedTime)
                        next[candidate] = candidate;
                }

                if (graph is null)
                {
                    foreach (var (e, to) in concrete)
                        if (e.IsControllable) Advance(e, to);
                }
                else
                {
                    // Select starts on the observer. A projected edge may require a
                    // hidden prefix; it is ready only at the actual concrete member.
                    var projected = graph.RepresentativeOf[node.State];
                    if (!distances!.TryGetValue(projected, out int d) || d > maxDepth - step ||
                        (graph.ObservableUncontrollables.Count == 0 && d > node.Remaining.TotalRemaining)) continue;
                    foreach (var (e, dest) in graph.Transitions[projected])
                        if (e.IsControllable && distances.ContainsKey(dest) && concrete.TryGetValue(e, out var to))
                            Advance(e, to);
                }
                if (controllableFirst && started) continue;
                // Traverse the timed epsilon closure one firing at a time; explore
                // all simultaneous deadlines, including any visible outcomes.
                foreach (var (e, to) in concrete)
                    if (!e.IsControllable && (graph is null || graph.RepresentativeOf.ContainsKey(to))) Advance(e, to);
            }
            frontier = next;
        }
        return solutions;
    }

    // General interleavings require identical clocks. Independent dispatch
    // keeps a Pareto frontier of clock vectors per discrete configuration.
    private sealed class Configuration(bool compareClocks) : IEqualityComparer<Node>
    {
        internal static readonly Configuration Instance = new(true);
        internal static readonly Configuration Discrete = new(false);

        public bool Equals(Node? x, Node? y)
        {
            if (ReferenceEquals(x, y)) return true;
            if (x is null || y is null || x.Position != y.Position || x.Rework != y.Rework ||
                !x.State.Equals(y.State) || (compareClocks && !x.Clocks.ClocksEqual(y.Clocks))) return false;
            if (ReferenceEquals(x.Remaining, y.Remaining)) return true;
            foreach (var (e, count) in x.Remaining.Counts)
                if (y.Remaining[e] != count) return false;
            return true;
        }

        public int GetHashCode(Node node)
        {
            int counts = 0;
            foreach (var (e, count) in node.Remaining.Counts) counts ^= HashCode.Combine(e, count);
            return HashCode.Combine(node.State, node.Position, node.Rework, compareClocks ? node.Clocks.GetClockHash() : 0, counts);
        }
    }
}
