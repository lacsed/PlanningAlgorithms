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
    public string Description => "Minimizes nominal makespan on a labelled supervisor quotient with bounded rework.";

    /// <summary>Plans on the quotient and reports its <see cref="AbstractionReport"/> in the result metadata.</summary>
    /// <remarks>
    /// Controllable-first is a heuristic; disable it to explore all timed interleavings. A designated
    /// rework firing allows an extra excursion of up to one simple cycle in the quotient. Starts must
    /// still match the production order exactly.
    /// </remarks>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        options ??= new();
        var (order, depth) = PlanningHelper.ResolveBatch(problem, options);
        var timer = Stopwatch.StartNew();
        var graph = MakespanPreservingAbstraction.Abstract(problem, _reworkEvents, _maxReworkDepth);
        var search = new TimedFrontier(problem, options, timer, graph);
        var best = search.Find(graph.InitialState, problem.InitialScheduler, order, depth,
            s => s.Equals(graph.TargetState)).FirstOrDefault()
            ?? throw new InvalidOperationException("No timed path on the quotient fulfills the production order.");

        var sequence = graph.Lift(best.Sequence());
        var metadata = new Dictionary<string, object> { [nameof(AbstractionReport)] = graph.Report };
        var result = PlanningHelper.BuildResult(Name, problem, sequence, timer.Elapsed.TotalMilliseconds,
            search.NodesExplored, options, metadata, order);
        // A sampled dispatch can reorder completions, so check the actual word as well.
        if (!result.Sequence.SequenceEqual(sequence)) graph.Lift(result.Sequence);
        if (result.Trace?.ReachedTargetState != true)
            throw new InvalidOperationException("The lifted schedule did not reach the concrete target.");
        return result;
    }
}

/// <summary>Layered timed search shared by quotient planning and concrete idle-to-idle factors.</summary>
internal sealed class TimedFrontier
{
    private readonly PlanningOptions _options;
    private readonly Stopwatch _timer;
    private readonly AbstractedSupervisor? _graph;
    private readonly Func<AbstractState, IReadOnlyDictionary<AbstractEvent, AbstractState>?> _outgoing;

    internal TimedFrontier(ISchedulingProblem problem, PlanningOptions options, Stopwatch timer,
        AbstractedSupervisor? graph = null)
    {
        _options = options;
        _timer = timer;
        _graph = graph;
        if (graph is null)
        {
            var rows = problem.Transitions;
            _outgoing = state => rows.GetValueOrDefault(state);
        }
        else _outgoing = state => graph.Transitions[state];
    }

    internal long NodesExplored { get; private set; }

    internal sealed record Node(AbstractState State, Scheduler Clocks, Restriction Remaining,
        int Rework, ImmutableStack<AbstractEvent> Path)
    {
        internal AbstractEvent[] Sequence()
        {
            var events = Path.ToArray();
            Array.Reverse(events);
            return events;
        }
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
        var solutions = Run(initial, depth, goal, _options.ControllableFirst);
        // Starting immediately may preclude a necessary completion.
        if (solutions.Count == 0 && _options.ControllableFirst) solutions = Run(initial, depth, goal, false);
        return solutions.OrderBy(n => n.Clocks.ElapsedTime).ToList();
    }

    private List<Node> Run(Node initial, int depth, Func<AbstractState, bool> goal, bool controllableFirst)
    {
        var solutions = new List<Node>();
        var frontier = new Dictionary<Node, Node>(Configuration.Instance) { [initial] = initial };
        int limit = _graph is { ReworkEvents.Count: > 0 } ? _graph.MaxReworkDepth : 0;
        // A rework label may begin a multi-edge return path. Budget a simple cycle per occurrence,
        // but grant the extra depth only to paths that actually took that label.
        long cycleLength = _graph?.Transitions.Count ?? 0;
        long maxDepth = depth + cycleLength * limit;
        for (long step = 0; frontier.Count != 0; step++)
        {
            var next = new Dictionary<Node, Node>(Configuration.Instance);
            foreach (var node in frontier.Values)
            {
                CheckBudget();
                if (step >= depth && node.Remaining.IsEmpty && goal(node.State))
                {
                    solutions.Add(node);
                    continue;
                }
                if (step == maxDepth) continue;
                NodesExplored++;
                var outgoing = _outgoing(node.State);
                if (outgoing is null) continue;

                bool Permitted(AbstractEvent e) => (!e.IsControllable || node.Remaining.CanFire(e)) &&
                    (_graph?.ReworkEvents.Contains(e) == true ? node.Rework < limit : step < depth + cycleLength * node.Rework);

                void Advance(AbstractEvent e)
                {
                    var candidate = new Node(outgoing[e], node.Clocks.Update(e),
                        e.IsControllable ? node.Remaining.Update(e) : node.Remaining,
                        node.Rework + (_graph?.ReworkEvents.Contains(e) == true ? 1 : 0), node.Path.Push(e));
                    if (!next.TryGetValue(candidate, out var other) || candidate.Clocks.ElapsedTime < other.Clocks.ElapsedTime)
                        next[candidate] = candidate;
                }

                // Follow forced chains one clock update at a time, without branching or skipping a deadline.
                if (_graph is not null && _graph.ForcedUncontrollables.TryGetValue(node.State, out var forced))
                {
                    if (Permitted(forced) && node.Clocks.IsEnabled(forced)) Advance(forced);
                    continue;
                }
                var enabled = node.Clocks.Enabled;
                enabled.IntersectWith(outgoing.Keys.Where(Permitted));
                bool startsOnly = controllableFirst && enabled.Any(e => e.IsControllable);
                foreach (var e in enabled)
                    if (!startsOnly || e.IsControllable) Advance(e);
            }
            frontier = next;
        }
        return solutions;
    }

    // Only elapsed time and history may differ. Equal clocks alone do not imply equal future orders.
    private sealed class Configuration : IEqualityComparer<Node>
    {
        internal static readonly Configuration Instance = new();

        public bool Equals(Node? x, Node? y)
        {
            if (ReferenceEquals(x, y)) return true;
            if (x is null || y is null || !x.State.Equals(y.State) || x.Rework != y.Rework ||
                x.Clocks.ActiveClocks.Count != y.Clocks.ActiveClocks.Count) return false;
            foreach (var (label, value) in x.Clocks.ActiveClocks)
                if (!y.Clocks.ActiveClocks.TryGetValue(label, out var other) || value != other) return false;
            foreach (var (label, count) in x.Remaining.Counts)
                if (y.Remaining[label] != count) return false;
            return true;
        }

        public int GetHashCode(Node node)
        {
            int clocks = 0, counts = 0;
            foreach (var (e, time) in node.Clocks.ActiveClocks) clocks ^= HashCode.Combine(e, time);
            foreach (var (e, count) in node.Remaining.Counts) counts ^= HashCode.Combine(e, count);
            return HashCode.Combine(node.State, node.Rework, clocks, counts);
        }
    }
}
