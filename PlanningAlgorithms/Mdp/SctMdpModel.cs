using PlanningDES;
using System;
using System.Collections.Generic;
using System.Linq;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Static transition system with per-state rewards, independent of any timed production order.</summary>
/// <remarks>The logical supervisor of Daniel's SCT-to-MDP mapping (thesis Def. 4.2): states are supervisor
/// states, actions are events, and the reward of a state is its number of active tasks.</remarks>
public interface ILogicalSystem
{
    /// <summary>Events that may label a transition.</summary>
    IReadOnlyList<AbstractEvent> Events { get; }

    /// <summary>Enumerates every state reachable from the initial state, pairing each modular or global state with its reward.</summary>
    IEnumerable<(object State, double Reward, IReadOnlyList<(AbstractEvent Event, object Next)> Transitions)> Explore();

    /// <summary>Gets the initial state object.</summary>
    object InitialState { get; }
}

/// <summary>The global supervisor of an <see cref="PlanningDES.ISchedulingProblem"/> as a logical system.</summary>
public sealed class MonolithicLogicalSystem : ILogicalSystem
{
    private readonly PlanningDES.ISchedulingProblem _problem;

    /// <summary>Wraps the problem's global transition table.</summary>
    public MonolithicLogicalSystem(PlanningDES.ISchedulingProblem problem) =>
        _problem = problem ?? throw new ArgumentNullException(nameof(problem));

    /// <inheritdoc/>
    public IReadOnlyList<AbstractEvent> Events => _problem.Events.Distinct().ToList();

    /// <inheritdoc/>
    public object InitialState => _problem.InitialState;

    /// <inheritdoc/>
    public IEnumerable<(object State, double Reward, IReadOnlyList<(AbstractEvent Event, object Next)> Transitions)> Explore()
    {
        var table = _problem.Transitions;
        var seen = new HashSet<AbstractState> { _problem.InitialState };
        var stack = new Stack<AbstractState>();
        stack.Push(_problem.InitialState);
        while (stack.Count > 0)
        {
            var state = stack.Pop();
            var row = new List<(AbstractEvent, object)>();
            if (table.TryGetValue(state, out var outgoing))
                foreach (var (e, next) in outgoing)
                {
                    row.Add((e, next));
                    if (seen.Add(next)) stack.Push(next);
                }
            yield return (state, state.ActiveTasks(), row);
        }
    }
}

/// <summary>Finite MDP obtained from an SCT supervisor by Daniel's mapping (thesis Def. 4.2 and Prop. 4.3).</summary>
/// <remarks>
/// <para>A controllable event enabled in <c>x</c> is a deterministic action (<c>P = 1</c>). All uncontrollable
/// events enabled in <c>x</c> induce the same distribution: each enabled uncontrollable event is equally likely,
/// so <c>P(x' | x, u) = |{e in Γ(x) ∩ Σu : δ(x, e) = x'}| / |Γ(x) ∩ Σu|</c>. They are therefore represented
/// by one aggregated uncontrollable action per state.</para>
/// <para>The reward <c>R(x')</c> depends only on the successor. States are numbered by breadth-first discovery
/// from the initial state, which is always state 0.</para>
/// </remarks>
public sealed class SctMdpModel
{
    private readonly Dictionary<object, int>? _index;

    internal SctMdpModel(AbstractEvent[] events, bool[] uncontrollable, double[] rewards, string[] labels,
        int[][] controllableEvents, int[][] controllableNext, int[][] uncontrollableEvents, int[][] uncontrollableNext,
        Dictionary<object, int>? index, object?[]? states)
    {
        Events = events;
        Uncontrollable = uncontrollable;
        Rewards = rewards;
        Labels = labels;
        ControllableEvents = controllableEvents;
        ControllableNext = controllableNext;
        UncontrollableNext = uncontrollableNext;
        UncontrollableEvents = uncontrollableEvents;
        _index = index;
        States = states;
    }

    /// <summary>Event alphabet, indexed by event id.</summary>
    public AbstractEvent[] Events { get; }

    /// <summary>Whether each event id is uncontrollable.</summary>
    public bool[] Uncontrollable { get; }

    /// <summary>Reward <c>R(x)</c> of every state.</summary>
    public double[] Rewards { get; }

    /// <summary>Human-readable labels of every state.</summary>
    public string[] Labels { get; }

    /// <summary>Enabled controllable event ids of every state, ascending.</summary>
    public int[][] ControllableEvents { get; }

    /// <summary>Successor of each enabled controllable event, parallel to <see cref="ControllableEvents"/>.</summary>
    public int[][] ControllableNext { get; }

    /// <summary>Enabled uncontrollable event ids of every state, parallel to <see cref="UncontrollableNext"/>.</summary>
    public int[][] UncontrollableEvents { get; }

    /// <summary>Successors of the enabled uncontrollable events of every state, with multiplicity.</summary>
    public int[][] UncontrollableNext { get; }

    /// <summary>Original state objects, when the model was built from a system rather than as a quotient.</summary>
    public object?[]? States { get; }

    /// <summary>Number of states.</summary>
    public int StateCount => Rewards.Length;

    /// <summary>Initial state index.</summary>
    public int InitialState => 0;

    /// <summary>Finds the index of an original state object.</summary>
    public bool TryGetIndex(object state, out int index)
    {
        if (_index is not null) return _index.TryGetValue(state, out index);
        index = -1;
        return false;
    }

    /// <summary>Builds the MDP of a logical supervisor, exploring it from its initial state.</summary>
    public static SctMdpModel FromSystem(ILogicalSystem system)
    {
        ArgumentNullException.ThrowIfNull(system);
        var events = system.Events.OrderBy(e => e.ToString(), StringComparer.Ordinal).ToArray();
        var ids = new Dictionary<AbstractEvent, int>();
        for (int i = 0; i < events.Length; i++) ids[events[i]] = i;

        var index = new Dictionary<object, int>();
        var order = new List<(object State, double Reward, IReadOnlyList<(AbstractEvent Event, object Next)> Transitions)>();
        foreach (var item in system.Explore())
        {
            if (index.ContainsKey(item.State)) continue;
            index[item.State] = order.Count;
            order.Add(item);
        }
        // Discovery order above follows the exploration stack; renumber breadth-first for determinism.
        var rows = order.ToDictionary(o => o.State, o => o);
        var bfs = new List<object> { system.InitialState };
        var bfsIndex = new Dictionary<object, int> { [system.InitialState] = 0 };
        for (int h = 0; h < bfs.Count; h++)
            foreach (var (_, next) in rows[bfs[h]].Transitions)
                if (bfsIndex.TryAdd(next, bfs.Count)) bfs.Add(next);

        int n = bfs.Count;
        var rewards = new double[n];
        var labels = new string[n];
        var ce = new int[n][];
        var cn = new int[n][];
        var un = new int[n][];
        var ue = new int[n][];
        var states = new object?[n];
        for (int x = 0; x < n; x++)
        {
            var item = rows[bfs[x]];
            rewards[x] = item.Reward;
            labels[x] = item.State.ToString() ?? x.ToString();
            states[x] = item.State;
            var c = new List<(int, int)>();
            var u = new List<(int, int)>();
            foreach (var (e, next) in item.Transitions)
            {
                if (!bfsIndex.TryGetValue(next, out int y)) continue;
                if (e.IsControllable) c.Add((ids[e], y));
                else u.Add((ids[e], y));
            }
            c.Sort();
            u.Sort();
            ce[x] = c.Select(p => p.Item1).ToArray();
            cn[x] = c.Select(p => p.Item2).ToArray();
            ue[x] = u.Select(p => p.Item1).ToArray();
            un[x] = u.Select(p => p.Item2).ToArray();
        }
        return new SctMdpModel(events, events.Select(e => !e.IsControllable).ToArray(), rewards, labels,
            ce, cn, ue, un, bfsIndex, states);
    }

    /// <summary>Successor of controllable event <paramref name="eventId"/> in <paramref name="state"/>, or -1.</summary>
    public int ControllableSuccessor(int state, int eventId)
    {
        var row = ControllableEvents[state];
        int i = Array.BinarySearch(row, eventId);
        return i >= 0 ? ControllableNext[state][i] : -1;
    }
}
