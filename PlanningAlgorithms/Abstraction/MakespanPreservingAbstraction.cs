using System;
using System.Collections.Frozen;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Abstraction;

/// <summary>Sizes before trimming and after taking the timed-language-preserving quotient.</summary>
/// <param name="OriginalStates">Number of concrete supervisor states.</param>
/// <param name="AbstractedStates">Number of live equivalence classes.</param>
/// <param name="OriginalTransitions">Number of concrete labelled edges.</param>
/// <param name="AbstractedTransitions">Number of quotient edges, including forced firings.</param>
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
        int maxReworkDepth, AbstractionReport report)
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
    }

    /// <summary>Representative of the concrete initial state.</summary>
    public AbstractState InitialState { get; }

    /// <summary>Representative of the concrete target, kept in its own class.</summary>
    public AbstractState TargetState { get; }

    /// <summary>Live quotient states, including sinks.</summary>
    public IEnumerable<AbstractState> States => Transitions.Keys;

    /// <summary>Exact event-labelled rows indexed by representative.</summary>
    public IReadOnlyDictionary<AbstractState, IReadOnlyDictionary<AbstractEvent, AbstractState>> Transitions { get; }

    /// <summary>Maps every retained concrete state to its class.</summary>
    public IReadOnlyDictionary<AbstractState, AbstractState> RepresentativeOf { get; }

    /// <summary>All concrete members of each class. The path prefix determines the actual member.</summary>
    public IReadOnlyDictionary<AbstractState, IReadOnlyList<AbstractState>> LiftMap { get; }

    /// <summary>Links in deterministic completion chains; each link still advances the scheduler.</summary>
    public IReadOnlyDictionary<AbstractState, AbstractEvent> ForcedUncontrollables { get; }

    /// <summary>Labels whose cumulative occurrences are bounded along each path.</summary>
    public IReadOnlySet<AbstractEvent> ReworkEvents { get; }

    /// <summary>Maximum number of designated rework firings in a schedule.</summary>
    public int MaxReworkDepth { get; }

    /// <summary>Reduction statistics for this graph.</summary>
    public AbstractionReport Report { get; }

    /// <summary>Checks a quotient path from the initial state and returns its concrete event word.</summary>
    /// <remarks>Labels are unchanged. Follow the actual member, never jump to a representative mid-path.</remarks>
    /// <exception cref="InvalidOperationException">An edge does not lift or exceeds the rework bound.</exception>
    public AbstractEvent[] Lift(IEnumerable<AbstractEvent> sequence)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        var concrete = _problem.Transitions;
        var state = _problem.InitialState;
        var result = new List<AbstractEvent>();
        int rework = 0;
        foreach (var e in sequence)
        {
            if (ReworkEvents.Contains(e) && ++rework > MaxReworkDepth)
                throw new InvalidOperationException("The sequence exceeds the rework bound.");
            if (!Transitions[RepresentativeOf[state]].TryGetValue(e, out var expected) ||
                !concrete.TryGetValue(state, out var row) || !row.TryGetValue(e, out var next) ||
                !RepresentativeOf.TryGetValue(next, out var actual) || !actual.Equals(expected))
                throw new InvalidOperationException($"Cannot lift event {e} at step {result.Count} from {state}.");
            result.Add(e);
            state = next;
        }
        return result.ToArray();
    }
}

/// <summary>Supervisor abstraction following Pena, Vilela, Alves and Rafael (IEEE TAC, 2021).</summary>
/// <remarks>
/// A conservative strong bisimulation keeps every firing visible. PlanningDES clocks depend on the
/// event word, so equal labelled continuations also have equal times from the same clock snapshot.
/// The rework budget is carried by the search rather than unrolling cycles in the graph.
/// </remarks>
public static class MakespanPreservingAbstraction
{
    /// <summary>Trims the supervisor and refines its live states to a stable labelled partition.</summary>
    /// <param name="problem">Scheduling problem supplying the supervisor and target.</param>
    /// <param name="reworkEvents">Optional rework labels (SBAI 2019); no labels are inferred.</param>
    /// <param name="maxReworkDepth">Path-wide rework limit. Zero excludes all designated edges.</param>
    /// <exception cref="InvalidOperationException">The initial state cannot reach the target.</exception>
    public static AbstractedSupervisor Abstract(ISchedulingProblem problem,
        ISet<AbstractEvent>? reworkEvents = null, int maxReworkDepth = 3)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentOutOfRangeException.ThrowIfNegative(maxReworkDepth);
        var supervisor = problem.Supervisor;
        var rows = supervisor.States.ToDictionary(s => s, _ => new Dictionary<AbstractEvent, AbstractState>());
        var rework = new HashSet<AbstractEvent>();
        int edgeCount = 0;
        foreach (var edge in supervisor.Transitions)
        {
            edgeCount++;
            if (reworkEvents?.Contains(edge.Trigger) == true)
            {
                rework.Add(edge.Trigger);
                if (maxReworkDepth == 0) continue;
            }
            rows[edge.Origin].Add(edge.Trigger, edge.Destination);
        }

        var live = LiveStates(rows, problem.InitialState, problem.TargetState);
        if (!live.Contains(problem.InitialState))
            throw new InvalidOperationException("The supervisor has no path to the target.");
        foreach (var state in live)
        {
            var row = rows[state];
            foreach (var (label, destination) in row)
                if (!live.Contains(destination)) row.Remove(label);
        }

        // Keep task ownership, not just the total: two different busy machines need not be equivalent.
        var blocks = live.GroupBy(s => (Initial: s.Equals(problem.InitialState), Target: s.Equals(problem.TargetState),
            s.IsMarked, Tasks: TaskProfile(s))).Select(g => g.ToArray()).ToList();
        var representatives = new Dictionary<AbstractState, AbstractState>(live.Count);
        while (true)
        {
            foreach (var block in blocks)
                foreach (var s in block) representatives[s] = block[0];
            var comparer = new SuccessorComparer(rows, representatives);
            var refined = new List<AbstractState[]>(blocks.Count);
            foreach (var block in blocks)
            {
                if (block.Length == 1) refined.Add(block);
                else refined.AddRange(block.GroupBy(s => s, comparer).Select(g => g.ToArray()));
            }
            if (refined.Count == blocks.Count) break;
            blocks = refined;
        }

        var graph = new Dictionary<AbstractState, IReadOnlyDictionary<AbstractEvent, AbstractState>>();
        foreach (var block in blocks)
        {
            var representative = block[0];
            graph.Add(representative, rows[representative].ToDictionary(pair => pair.Key,
                pair => representatives[pair.Value]).AsReadOnly());
        }
        int edges = graph.Values.Sum(row => row.Count);
        static double Reduction(int before, int after) => before == 0 ? 0 : 100d * (before - after) / before;
        var report = new AbstractionReport(rows.Count, graph.Count, edgeCount, edges,
            Reduction(rows.Count, graph.Count), Reduction(edgeCount, edges), rework.Count);
        return new AbstractedSupervisor(problem, graph, representatives, rework.ToFrozenSet(), maxReworkDepth, report);
    }

    private static string TaskProfile(AbstractState state) => state is AbstractCompoundState compound
        ? $"({string.Join(',', compound.S.Select(TaskProfile))})"
        : state.ActiveTasks().ToString(System.Globalization.CultureInfo.InvariantCulture);

    // First traverse from the initial state, then follow only reached edges backwards from the target.
    internal static HashSet<AbstractState> LiveStates(
        Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> rows,
        AbstractState initial, AbstractState target)
    {
        var predecessors = new Dictionary<AbstractState, List<AbstractState>> { [initial] = [] };
        var queue = new Queue<AbstractState>();
        queue.Enqueue(initial);
        while (queue.TryDequeue(out var state))
        {
            if (!rows.TryGetValue(state, out var row)) continue;
            foreach (var next in row.Values)
            {
                if (!predecessors.TryGetValue(next, out var sources))
                {
                    predecessors.Add(next, sources = []);
                    queue.Enqueue(next);
                }
                sources.Add(state);
            }
        }
        var live = new HashSet<AbstractState>();
        if (!predecessors.ContainsKey(target)) return live;
        live.Add(target);
        queue.Enqueue(target);
        while (queue.TryDequeue(out var state))
            foreach (var source in predecessors[state])
                if (live.Add(source)) queue.Enqueue(source);
        return live;
    }

    // Row order is immaterial. A hash collision never substitutes for comparing exact labels and classes.
    private sealed class SuccessorComparer(Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> rows,
        Dictionary<AbstractState, AbstractState> classes) : IEqualityComparer<AbstractState>
    {
        public bool Equals(AbstractState? x, AbstractState? y)
        {
            if (ReferenceEquals(x, y)) return true;
            if (x is null || y is null || rows[x].Count != rows[y].Count) return false;
            foreach (var (label, next) in rows[x])
                if (!rows[y].TryGetValue(label, out var other) || !classes[next].Equals(classes[other])) return false;
            return true;
        }

        public int GetHashCode(AbstractState state)
        {
            int hash = 0;
            foreach (var (label, next) in rows[state]) hash ^= HashCode.Combine(label, classes[next]);
            return hash;
        }
    }
}
