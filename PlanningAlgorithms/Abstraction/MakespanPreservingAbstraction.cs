using System;
using System.Collections.Frozen;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Abstraction;

/// <summary>Sizes before trimming and after taking the observer projection.</summary>
/// <param name="OriginalStates">Number of concrete supervisor states.</param>
/// <param name="AbstractedStates">Number of live equivalence classes.</param>
/// <param name="OriginalTransitions">Number of concrete labelled edges.</param>
/// <param name="AbstractedTransitions">Number of quotient edges, excluding hidden firings.</param>
/// <param name="StateReductionPercent">Percentage of original states removed.</param>
/// <param name="TransitionReductionPercent">Percentage of original edges removed.</param>
/// <param name="ReworkEventsHandled">Distinct designated labels found in the supervisor.</param>
public sealed record AbstractionReport(int OriginalStates, int AbstractedStates, int OriginalTransitions,
    int AbstractedTransitions, double StateReductionPercent, double TransitionReductionPercent,
    int ReworkEventsHandled);

/// <summary>A deterministic quotient whose states are concrete representatives, not new event labels.</summary>
public sealed class AbstractedSupervisor
{
    private readonly ISchedulingProblem _problem;

    internal AbstractedSupervisor(ISchedulingProblem problem,
        Dictionary<AbstractState, IReadOnlyDictionary<AbstractEvent, AbstractState>> transitions,
        Dictionary<AbstractState, AbstractState> representatives, IReadOnlySet<AbstractEvent> reworkEvents,
        int maxReworkDepth, AbstractionReport report, IReadOnlySet<AbstractEvent> observable, bool verified,
        bool independent)
    {
        _problem = problem;
        InitialState = representatives[problem.InitialState];
        TargetState = representatives[problem.TargetState];
        Transitions = transitions.AsReadOnly();
        RepresentativeOf = representatives.AsReadOnly();
        LiftMap = representatives.GroupBy(pair => pair.Value).ToDictionary(g => g.Key,
            g => (IReadOnlyList<AbstractState>)g.Select(pair => pair.Key).ToList().AsReadOnly()).AsReadOnly();
        ForcedUncontrollables = transitions.Where(row => row.Value.Count == 1 && !row.Value.Keys.Single().IsControllable)
            .ToDictionary(row => row.Key, row => row.Value.Keys.Single()).AsReadOnly();
        ReworkEvents = reworkEvents;
        MaxReworkDepth = maxReworkDepth;
        Report = report;
        ObservableUncontrollables = observable;
        ObserverPropertySatisfied = verified;
        IndependentCompletions = independent;
    }

    /// <summary>Representative of the concrete initial state.</summary>
    public AbstractState InitialState { get; }

    /// <summary>Representative of the concrete target, reachable by hidden closure.</summary>
    public AbstractState TargetState { get; }

    /// <summary>Live quotient states, including sinks.</summary>
    public IEnumerable<AbstractState> States => Transitions.Keys;

    /// <summary>Exact event-labelled rows indexed by representative.</summary>
    public IReadOnlyDictionary<AbstractState, IReadOnlyDictionary<AbstractEvent, AbstractState>> Transitions { get; }

    /// <summary>Maps every retained concrete state to its class.</summary>
    public IReadOnlyDictionary<AbstractState, AbstractState> RepresentativeOf { get; }

    /// <summary>All concrete members of each class. The path prefix determines the actual member.</summary>
    public IReadOnlyDictionary<AbstractState, IReadOnlyList<AbstractState>> LiftMap { get; }

    /// <summary>Projected rows with a single visible, uncontrollable successor.</summary>
    public IReadOnlyDictionary<AbstractState, AbstractEvent> ForcedUncontrollables { get; }

    /// <summary>Labels whose cumulative occurrences are bounded along each path.</summary>
    public IReadOnlySet<AbstractEvent> ReworkEvents { get; }

    /// <summary>Maximum number of designated rework firings in a schedule.</summary>
    public int MaxReworkDepth { get; }

    /// <summary>Reduction statistics for this graph.</summary>
    public AbstractionReport Report { get; }

    /// <summary>True after checking the generated, marked and target languages of the final projection.</summary>
    public bool ObserverPropertySatisfied { get; }

    /// <summary>Uncontrollable labels retained to distinguish otherwise ambiguous outcomes.</summary>
    public IReadOnlySet<AbstractEvent> ObservableUncontrollables { get; }

    internal bool IndependentCompletions { get; }

    internal bool Visible(AbstractEvent e) => e.IsControllable || ObservableUncontrollables.Contains(e);

    /// <summary>Completes an observable word on nominal clocks, or checks an explicit concrete path.</summary>
    /// <remarks>Words containing hidden firings are treated as explicit, including partial paths.
    /// On an extended observer a starts-only policy leaves the outcome labels unspecified.</remarks>
    public AbstractEvent[] Lift(IEnumerable<AbstractEvent> sequence)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        var word = sequence.ToArray();
        if (word.Any(e => !Visible(e)))
        {
            CheckPath(word);
            return word;
        }
        if (ObservableUncontrollables.Count != 0 && word.All(e => e.IsControllable))
            return TimedFrontier.Lift(_problem, this, word, terminate: true, startsOnly: true);
        var projected = InitialState;
        foreach (var e in word)
        {
            if (!Transitions[projected].TryGetValue(e, out var next))
                throw new InvalidOperationException($"No projected transition on {e} from {projected}.");
            projected = next;
        }
        return TimedFrontier.Lift(_problem, this, word, projected.Equals(TargetState));
    }

    internal void CheckPath(IEnumerable<AbstractEvent> sequence)
    {
        var rows = _problem.Transitions;
        var state = _problem.InitialState;
        var projected = InitialState;
        int rework = 0;
        foreach (var e in sequence)
        {
            if (ReworkEvents.Contains(e) && ++rework > MaxReworkDepth)
                throw new InvalidOperationException("The sequence exceeds the rework bound.");
            if (!rows.TryGetValue(state, out var row) || !row.TryGetValue(e, out var next) ||
                !RepresentativeOf.TryGetValue(next, out var actual) ||
                !(Visible(e) ? Transitions[projected].TryGetValue(e, out var dest) && dest.Equals(actual)
                             : projected.Equals(actual)))
                throw new InvalidOperationException($"Cannot lift {e} from {state}.");
            state = next;
            projected = actual;
        }
    }
}

/// <summary>Natural observer abstraction (Pena, Vilela, Alves and Rafael, IEEE TAC, 2021).</summary>
public static class MakespanPreservingAbstraction
{
    /// <summary>Projects onto starts and the smallest extension needed to observe termination.</summary>
    public static AbstractedSupervisor Abstract(ISchedulingProblem problem,
        ISet<AbstractEvent>? reworkEvents = null, int maxReworkDepth = 3) =>
        Create(problem, reworkEvents, maxReworkDepth, null);

    internal static AbstractedSupervisor Create(ISchedulingProblem problem,
        ISet<AbstractEvent>? reworkEvents, int maxReworkDepth, Scheduler? clocks)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentOutOfRangeException.ThrowIfNegative(maxReworkDepth);
        var model = new Model(problem.Transitions, problem.InitialState, problem.TargetState,
            reworkEvents, maxReworkDepth);
        if (!model.Live[model.Initial])
            throw new InvalidOperationException("The supervisor has no path to the target.");

        // A direct loss across a hidden edge makes its label mandatory in *every* extension:
        // hiding more events in any matching continuation would also match the old projection.
        // For deeper conflicts try extensions in increasing cardinality. The usual factory
        // case verifies in one pass, with no alphabet search or state-pair product.
        var pending = new PriorityQueue<HashSet<AbstractEvent>, int>();
        var seen = new HashSet<HashSet<AbstractEvent>>(HashSet<AbstractEvent>.CreateSetComparer());
        void Enqueue(HashSet<AbstractEvent> added)
        {
            if (seen.Add(added)) pending.Enqueue(added, added.Count);
        }
        Enqueue([]);
        while (pending.TryDequeue(out var added, out _))
        {
            var projection = new Projection(model, added);
            if (projection.Verified)
                return projection.Build(problem, maxReworkDepth, clocks is not null && added.Count == 0 &&
                    model.Rework.Count == 0 && model.IndependentCompletions(clocks));
            if (projection.Required.Count != 0)
                Enqueue([.. added, .. projection.Required]);
            else
                foreach (var e in projection.Hidden) Enqueue([.. added, e]);
        }
        throw new InvalidOperationException("Cannot determinize the supervisor.");
    }

    internal static HashSet<AbstractState> LiveStates(
        Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> rows,
        AbstractState initial, AbstractState target)
    {
        var model = new Model(rows, initial, target, null, 0);
        return model.States.Where((_, i) => model.Live[i]).ToHashSet();
    }

    private readonly record struct Edge(int From, AbstractEvent Label, int To);

    // Index the materialized transition table once. In particular, don't reconstruct
    // UltraDES compound states by enumerating the monolithic supervisor's edges again.
    private sealed class Model
    {
        internal readonly List<AbstractState> States;
        internal readonly List<Edge> Edges = [];
        internal readonly HashSet<AbstractEvent> Rework = [];
        internal readonly int Initial, Target, OriginalEdges;
        internal readonly bool[] Live;

        internal Model(Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> rows,
            AbstractState initial, AbstractState target, ISet<AbstractEvent>? rework, int limit)
        {
            States = new(rows.Count);
            var ids = new Dictionary<AbstractState, int>(rows.Count);
            int Id(AbstractState state)
            {
                if (ids.TryGetValue(state, out int id)) return id;
                ids.Add(state, States.Count);
                States.Add(state);
                return States.Count - 1;
            }
            Initial = Id(initial);

            OriginalEdges = rows.Values.Sum(r => r.Count);
            Edges.Capacity = OriginalEdges;
            if (rework is { Count: > 0 })
                foreach (var row in rows.Values)
                    foreach (var e in row.Keys)
                        if (rework.Contains(e)) Rework.Add(e);
            // BFS discovers only reachable sources and includes destinations without rows.
            for (int i = 0; i < States.Count; ++i)
            {
                if (!rows.TryGetValue(States[i], out var row)) continue;
                foreach (var (label, next) in row)
                    if (limit != 0 || !Rework.Contains(label)) Edges.Add(new(i, label, Id(next)));
            }
            bool reachable = ids.TryGetValue(target, out Target);
            Live = new bool[States.Count];
            if (!reachable) return;
            var incoming = new List<int>?[States.Count];
            foreach (var edge in Edges) (incoming[edge.To] ??= []).Add(edge.From);
            var queue = new Queue<int>();
            Live[Target] = true;
            queue.Enqueue(Target);
            while (queue.TryDequeue(out int id))
            {
                if (incoming[id] is not { } sources) continue;
                foreach (int source in sources)
                    if (!Live[source])
                    {
                        Live[source] = true;
                        queue.Enqueue(source);
                    }
            }
            Edges.RemoveAll(edge => !Live[edge.To]);
        }

        // Sufficient conditions for earliest dispatch of a fixed projected word:
        // a completion is pending exactly while enabled in the supervisor, changes
        // no other clock, and commutes with every co-enabled event (diamond law).
        // The idle target forces every pending completion to occur. Thus an earlier
        // deadline can always be moved left to its firing time without disabling a
        // start or delaying any later deadline. Otherwise retain all interleavings.
        internal bool IndependentCompletions(Scheduler initial)
        {
            var labels = Edges.Select(e => e.Label).Distinct().ToArray();
            int n = States.Count, width = labels.Length;
            // Only use a dense index for small alphabets; this is an optimization.
            if (width > 64 || (long)n * width > 16_000_000) return false;
            var ids = new Dictionary<AbstractEvent, int>();
            for (int i = 0; i < width; ++i) ids.Add(labels[i], i);
            var dest = new int[n * width];
            var enabled = new ulong[n];
            var pending = new ulong[n];
            foreach (var (from, label, to) in Edges)
            {
                int e = ids[label];
                dest[from * width + e] = to + 1;
                enabled[from] |= 1UL << e;
                if (!label.IsControllable) pending[from] |= 1UL << e;
            }
            ulong active = 0;
            foreach (var (label, time) in initial.ActiveClocks)
            {
                if (time < 0 || float.IsNaN(time)) return false;
                if (label.IsControllable || !float.IsFinite(time)) continue;
                if (!ids.TryGetValue(label, out int e)) return false;
                active |= 1UL << e;
            }
            if (active != pending[Initial] || pending[Target] != 0) return false;
            var triggers = new ulong[width];
            foreach (var (start, rules) in initial.TimeTable)
            {
                if (!ids.TryGetValue(start, out int e)) continue;
                if (!start.IsControllable) return false;
                foreach (var (end, dt) in rules)
                {
                    if (!float.IsFinite(dt) || dt < 0) return false;
                    if (end.IsControllable) continue;
                    if (!ids.TryGetValue(end, out int u)) return false;
                    triggers[e] |= 1UL << u;
                }
            }
            for (int i = 0; i < n; ++i)
                for (ulong mask = enabled[i]; mask != 0; mask &= mask - 1)
                {
                    int e = BitOperations.TrailingZeroCount(mask);
                    int j = dest[i * width + e] - 1;
                    ulong others = pending[i] & ~(1UL << e);
                    if ((others & triggers[e]) != 0 || pending[j] != (others | triggers[e])) return false;
                    for (; others != 0; others &= others - 1)
                    {
                        int u = BitOperations.TrailingZeroCount(others);
                        int k = dest[i * width + u] - 1;
                        if (dest[k * width + e] != dest[j * width + u]) return false;
                    }
                }
            return true;
        }
    }

    // Compute the least deterministic congruence identifying epsilon endpoints.
    // This fuses overlapping subset states: in an observer, two subsets sharing
    // a concrete member must have identical projected continuation languages.
    private sealed class Projection
    {
        private readonly Model _model;
        private readonly HashSet<AbstractEvent> _added;
        private readonly int[] _parent;
        private readonly Dictionary<AbstractEvent, int>?[] _rows;
        internal readonly HashSet<AbstractEvent> Required = [];
        internal readonly HashSet<AbstractEvent> Hidden = [];
        internal readonly bool Verified;

        private bool Visible(AbstractEvent e) => e.IsControllable || _added.Contains(e);

        private int Root(int i)
        {
            while (_parent[i] >= 0)
            {
                int p = _parent[i];
                if (_parent[p] >= 0) _parent[i] = _parent[p];
                i = p;
            }
            return i;
        }

        internal Projection(Model model, HashSet<AbstractEvent> added)
        {
            _model = model;
            _added = added;
            int n = model.States.Count;
            _parent = new int[n];
            Array.Fill(_parent, -1);
            _rows = new Dictionary<AbstractEvent, int>?[n];
            var incoming = new List<int>?[n];
            var sources = new Dictionary<AbstractEvent, List<int>>();
            foreach (var (from, label, to) in model.Edges)
            {
                if (Visible(label))
                {
                    if (!sources.TryGetValue(label, out var list)) sources.Add(label, list = []);
                    list.Add(from);
                }
                else if (from != to)
                {
                    Hidden.Add(label);
                    (incoming[to] ??= []).Add(from);
                    Union(Root(from), Root(to));
                }
            }

            var merges = new Queue<(int, int)>();
            void Add(int root, AbstractEvent label, int to)
            {
                var row = _rows[root] ??= [];
                if (!row.TryAdd(label, to) && Root(row[label]) != Root(to)) merges.Enqueue((row[label], to));
            }
            foreach (var (from, label, to) in model.Edges)
                if (Visible(label)) Add(Root(from), label, to);
            while (merges.TryDequeue(out var pair))
            {
                int a = Root(pair.Item1), b = Root(pair.Item2);
                if (a == b) continue;
                int root = Union(a, b), other = root == a ? b : a;
                if (_rows[other] is not { } row) continue;
                foreach (var (label, to) in row) Add(root, label, to);
                _rows[other] = null;
            }

            // Reverse epsilon-closure per option, including two distinct termination
            // predicates. Every member's option set is contained in its class union;
            // equality of cardinalities therefore proves set equality. Determinism
            // above extends this one-step test to arbitrary observable suffixes.
            var actual = new int[n];
            var expected = new int[n];
            var seen = new int[n];
            var counted = new int[n];
            var queue = new Queue<int>();
            int stamp = 0;
            void Check(IEnumerable<int> seeds)
            {
                stamp++;
                foreach (int seed in seeds)
                {
                    int root = Root(seed);
                    if (counted[root] != stamp)
                    {
                        counted[root] = stamp;
                        expected[root]++;
                    }
                    seen[seed] = stamp;
                    queue.Enqueue(seed);
                }
                while (queue.TryDequeue(out int state))
                {
                    actual[state]++;
                    if (incoming[state] is not { } predecessors) continue;
                    foreach (int p in predecessors)
                        if (seen[p] != stamp)
                        {
                            seen[p] = stamp;
                            queue.Enqueue(p);
                        }
                }
            }
            foreach (var seeds in sources.Values) Check(seeds);
            Check(Enumerable.Range(0, n).Where(i => model.Live[i] && model.States[i].IsMarked));
            Check([model.Target]);
            Verified = true;
            for (int i = 0; i < n; i++)
                if (actual[i] != expected[Root(i)]) Verified = false;
            if (!Verified)
                foreach (var (from, label, to) in model.Edges)
                    if (!Visible(label) && actual[from] != actual[to]) Required.Add(label);
        }

        private int Union(int a, int b)
        {
            if (a == b) return a;
            if (_parent[a] > _parent[b]) (a, b) = (b, a);
            _parent[a] += _parent[b];
            _parent[b] = a;
            return a;
        }

        internal AbstractedSupervisor Build(ISchedulingProblem problem, int limit, bool independent)
        {
            var states = _model.States;
            var names = new Dictionary<int, AbstractState>();
            for (int i = 0; i < states.Count; i++)
            {
                if (!_model.Live[i]) continue;
                int root = Root(i);
                if (!names.TryGetValue(root, out var name) || (!name.IsMarked && states[i].IsMarked))
                    names[root] = states[i];
            }
            names[Root(_model.Target)] = states[_model.Target];
            var representatives = new Dictionary<AbstractState, AbstractState>(states.Count);
            for (int i = 0; i < states.Count; i++)
                if (_model.Live[i]) representatives.Add(states[i], names[Root(i)]);
            var graph = new Dictionary<AbstractState, IReadOnlyDictionary<AbstractEvent, AbstractState>>(names.Count);
            int edges = 0;
            foreach (var (root, name) in names)
            {
                var row = new Dictionary<AbstractEvent, AbstractState>();
                if (_rows[root] is { } outgoing)
                    foreach (var (label, to) in outgoing) row.Add(label, names[Root(to)]);
                graph.Add(name, row.AsReadOnly());
                edges += row.Count;
            }
            static double Reduction(int n, int m) => n == 0 ? 0 : 100d * (n - m) / n;
            int original = checked((int)problem.Supervisor.Size);
            var report = new AbstractionReport(original, graph.Count, _model.OriginalEdges, edges,
                Reduction(original, graph.Count), Reduction(_model.OriginalEdges, edges), _model.Rework.Count);
            return new AbstractedSupervisor(problem, graph, representatives, _model.Rework.ToFrozenSet(),
                limit, report, _added.ToFrozenSet(), Verified, independent);
        }
    }
}
