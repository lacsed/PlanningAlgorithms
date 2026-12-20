using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>One local supervisor extracted as a compact indexed transition system with additive rewards.</summary>
public sealed class LocalSupervisorMdp
{
    internal LocalSupervisorMdp(
        int index,
        int stateCount,
        double[] rewards,
        bool[] inAlphabet,
        int[] alphabet,
        Dictionary<int, int>[] transitions,
        Dictionary<object, int> stateIndex,
        AbstractState[] states,
        int[] sharedComponents,
        int[][] sharedComponentValues)
    {
        Index = index;
        StateCount = stateCount;
        Rewards = rewards;
        InAlphabet = inAlphabet;
        Alphabet = alphabet;
        Transitions = transitions;
        StateIndex = stateIndex;
        States = states;
        SharedComponents = sharedComponents;
        SharedComponentValues = sharedComponentValues;
    }

    /// <summary>Zero-based module index.</summary>
    public int Index { get; }

    /// <summary>Number of reachable local states.</summary>
    public int StateCount { get; }

    /// <summary>Additive local reward r_i(x_i) such that sum_i r_i(x_i) = R(x) on every global state.</summary>
    public double[] Rewards { get; }

    /// <summary>Whether global event id belongs to this module's alphabet.</summary>
    public bool[] InAlphabet { get; }

    /// <summary>Global event ids belonging to this module's alphabet.</summary>
    public int[] Alphabet { get; }

    /// <summary>Per local state: global event id to next local state.</summary>
    public Dictionary<int, int>[] Transitions { get; }

    /// <summary>Maps an UltraDES local state object to its local index 0..StateCount-1.</summary>
    public Dictionary<object, int> StateIndex { get; }

    /// <summary>Local states ordered by BFS discovery (index 0 is initial).</summary>
    public AbstractState[] States { get; }

    /// <summary>Ids of shared plant components present in this module.</summary>
    public int[] SharedComponents { get; }

    /// <summary>Per local state: integer value of each shared component in <see cref="SharedComponents"/>.</summary>
    public int[][] SharedComponentValues { get; }
}

/// <summary>Factored representation of an <see cref="IModularSchedulingProblem"/> for formal modular MDP methods.</summary>
public sealed class ModularMdpDecomposition
{
    private readonly IModularSchedulingProblem _problem;
    private readonly Dictionary<AbstractEvent, int> _eventIds;

    private ModularMdpDecomposition(
        IModularSchedulingProblem problem,
        AbstractEvent[] events,
        bool[] isControllable,
        Dictionary<AbstractEvent, int> eventIds,
        LocalSupervisorMdp[] modules,
        int[][] eventModules,
        int[] sharedComponentDomains,
        double maxTotalReward)
    {
        _problem = problem;
        Events = events;
        IsControllable = isControllable;
        _eventIds = eventIds;
        Modules = modules;
        EventModules = eventModules;
        SharedComponentDomains = sharedComponentDomains;
        MaxTotalReward = maxTotalReward;
    }

    /// <summary>Global alphabet across all local supervisors.</summary>
    public AbstractEvent[] Events { get; }

    /// <summary>Whether each global event id is controllable.</summary>
    public bool[] IsControllable { get; }

    /// <summary>Extracted local supervisor modules.</summary>
    public LocalSupervisorMdp[] Modules { get; }

    /// <summary>For each global event id, the module indices whose alphabet contains that event.</summary>
    public int[][] EventModules { get; }

    /// <summary>Domain size of each shared plant component (components appearing in 2 or more local supervisors).</summary>
    public int[] SharedComponentDomains { get; }

    /// <summary>Total number of local states across all modules: sum_i |X_i|.</summary>
    public int TotalLocalStates => Modules.Sum(m => m.StateCount);

    /// <summary>Upper bound on the global reward R(x) = sum_i r_i(x_i).</summary>
    public double MaxTotalReward { get; }

    /// <summary>Underlying modular scheduling problem.</summary>
    public IModularSchedulingProblem Problem => _problem;

    /// <summary>Extracts the factored modular MDP structure from a modular scheduling problem.</summary>
    public static ModularMdpDecomposition FromProblem(IModularSchedulingProblem problem)
    {
        ArgumentNullException.ThrowIfNull(problem);
        var locals = problem.LocalSupervisors;
        if (locals.Count == 0)
            throw new ArgumentException("Problem has no local supervisors.", nameof(problem));

        var events = problem.Events
            .Concat(locals.SelectMany(l => l.Events))
            .Distinct()
            .OrderBy(e => e.ToString(), StringComparer.Ordinal)
            .ToArray();
        var eventIds = events.Select((e, i) => (e, i)).ToDictionary(p => p.e, p => p.i);
        var isControllable = events.Select(e => e.IsControllable).ToArray();

        // Pass 1: BFS every local supervisor and compute the changing-event signature of every component position.
        var orders = new List<AbstractState>[locals.Count];
        var stateIndices = new Dictionary<object, int>[locals.Count];
        var rawRows = new Dictionary<int, int>[locals.Count][];
        var initials = new AbstractState[locals.Count][];
        var changingEvents = new HashSet<int>[locals.Count][];
        var hasTasks = new bool[locals.Count][];

        for (int i = 0; i < locals.Count; i++)
        {
            var sup = locals[i];
            var table = sup.Transitions.GroupBy(t => t.Origin).ToDictionary(g => g.Key, g => g.ToList());
            var stateIndex = new Dictionary<object, int>();
            var order = new List<AbstractState>();
            var queue = new Queue<AbstractState>();
            stateIndex[sup.InitialState] = 0;
            order.Add(sup.InitialState);
            queue.Enqueue(sup.InitialState);

            while (queue.Count > 0)
            {
                var s = queue.Dequeue();
                if (!table.TryGetValue(s, out var row)) continue;
                foreach (var t in row)
                {
                    if (stateIndex.TryAdd(t.Destination, order.Count))
                    {
                        order.Add(t.Destination);
                        queue.Enqueue(t.Destination);
                    }
                }
            }

            orders[i] = order;
            stateIndices[i] = stateIndex;
            initials[i] = sup.InitialState is AbstractCompoundState ic ? ic.S.ToArray() : [sup.InitialState];
            int numPos = initials[i].Length;
            changingEvents[i] = Enumerable.Range(0, numPos).Select(_ => new HashSet<int>()).ToArray();
            hasTasks[i] = new bool[numPos];

            var rows = new Dictionary<int, int>[order.Count];
            for (int s = 0; s < order.Count; s++)
            {
                var st = order[s];
                var srcParts = st is AbstractCompoundState sc ? sc.S.ToArray() : [st];
                for (int j = 0; j < Math.Min(numPos, srcParts.Length); j++)
                    if (srcParts[j].ActiveTasks() > 0) hasTasks[i][j] = true;
                var dict = new Dictionary<int, int>();
                if (table.TryGetValue(st, out var outgoing))
                {
                    foreach (var t in outgoing)
                    {
                        int eid = eventIds[t.Trigger];
                        int dst = stateIndex[t.Destination];
                        dict[eid] = dst;
                        var dstParts = t.Destination is AbstractCompoundState dc ? dc.S.ToArray() : [t.Destination];
                        int len = Math.Min(srcParts.Length, dstParts.Length);
                        for (int j = 0; j < len; j++)
                        {
                            if (!Equals(srcParts[j], dstParts[j]))
                                changingEvents[i][j].Add(eid);
                        }
                    }
                }
                rows[s] = dict;
            }
            rawRows[i] = rows;
        }

        // Pass 2: Identify shared plant components across different local supervisors.
        // Two positions (i, j) and (k, l) represent the same plant component iff they have the same
        // initial state and the exact same non-empty set of events that modify that component.
        var positions = new List<(int Local, int Pos, AbstractState Init, HashSet<int> ChangedBy)>();
        for (int i = 0; i < locals.Count; i++)
            for (int j = 0; j < initials[i].Length; j++)
                positions.Add((i, j, initials[i][j], changingEvents[i][j]));

        var parent = Enumerable.Range(0, positions.Count).ToArray();
        int Find(int x)
        {
            while (parent[x] != x) x = parent[x] = parent[parent[x]];
            return x;
        }
        for (int a = 0; a < positions.Count; a++)
        {
            if (positions[a].ChangedBy.Count == 0) continue;
            for (int b = a + 1; b < positions.Count; b++)
            {
                if (positions[a].Local == positions[b].Local) continue;
                if (positions[b].ChangedBy.Count == 0) continue;
                if (Equals(positions[a].Init, positions[b].Init) &&
                    positions[a].ChangedBy.SetEquals(positions[b].ChangedBy))
                {
                    parent[Find(a)] = Find(b);
                }
            }
        }

        var groups = Enumerable.Range(0, positions.Count).GroupBy(Find).ToList();
        var weightPerPos = new int[positions.Count];
        var sharedIdPerPos = new int[positions.Count];
        Array.Fill(sharedIdPerPos, -1);

        int sharedCount = 0;
        foreach (var g in groups)
        {
            var members = g.ToList();
            int distinctModules = members.Select(k => positions[k].Local).Distinct().Count();
            int taskCarryingModules = members
                .Where(k => hasTasks[positions[k].Local][positions[k].Pos])
                .Select(k => positions[k].Local)
                .Distinct()
                .Count();
            int rewardWeight = Math.Max(1, taskCarryingModules);
            foreach (int k in members)
                weightPerPos[k] = rewardWeight;
            // Only mark as a shared VE component if it appears at most once per module and in >= 2 modules.
            if (distinctModules >= 2 && distinctModules == members.Count)
            {
                int cid = sharedCount++;
                foreach (int k in members)
                    sharedIdPerPos[k] = cid;
            }
        }

        var posWeights = new int[locals.Count][];
        var posSharedId = new int[locals.Count][];
        for (int i = 0; i < locals.Count; i++)
        {
            posWeights[i] = new int[initials[i].Length];
            posSharedId[i] = new int[initials[i].Length];
        }
        for (int k = 0; k < positions.Count; k++)
        {
            var (loc, pos, _, _) = positions[k];
            posWeights[loc][pos] = weightPerPos[k];
            posSharedId[loc][pos] = sharedIdPerPos[k];
        }

        // Pass 3: Build LocalSupervisorMdp instances with exact additive rewards and shared component domains.
        var sharedValueMaps = Enumerable.Range(0, sharedCount)
            .Select(_ => new Dictionary<AbstractState, int>())
            .ToArray();

        var modules = new LocalSupervisorMdp[locals.Count];
        double maxReward = 0;

        for (int i = 0; i < locals.Count; i++)
        {
            var sup = locals[i];
            var order = orders[i];
            var inAlpha = new bool[events.Length];
            foreach (var e in sup.Events)
                if (eventIds.TryGetValue(e, out int id))
                    inAlpha[id] = true;
            var alpha = Enumerable.Range(0, events.Length).Where(id => inAlpha[id]).ToArray();

            var sharedPosList = new List<(int Pos, int CompId)>();
            for (int j = 0; j < posSharedId[i].Length; j++)
                if (posSharedId[i][j] >= 0)
                    sharedPosList.Add((j, posSharedId[i][j]));

            var sharedComps = sharedPosList.Select(p => p.CompId).ToArray();
            var sharedVals = new int[order.Count][];
            var rewards = new double[order.Count];
            double localMaxR = 0;

            for (int s = 0; s < order.Count; s++)
            {
                var st = order[s];
                var parts = st is AbstractCompoundState c ? c.S.ToArray() : [st];
                double r = 0;
                for (int j = 0; j < parts.Length; j++)
                    r += parts[j].ActiveTasks() / (double)posWeights[i][j];
                rewards[s] = r;
                if (r > localMaxR) localMaxR = r;

                var sv = new int[sharedPosList.Count];
                for (int k = 0; k < sharedPosList.Count; k++)
                {
                    var (pos, cid) = sharedPosList[k];
                    var val = parts[pos];
                    var map = sharedValueMaps[cid];
                    if (!map.TryGetValue(val, out int vid))
                    {
                        vid = map.Count;
                        map[val] = vid;
                    }
                    sv[k] = vid;
                }
                sharedVals[s] = sv;
            }

            maxReward += localMaxR;
            modules[i] = new LocalSupervisorMdp(
                i, order.Count, rewards, inAlpha, alpha, rawRows[i], stateIndices[i],
                order.ToArray(), sharedComps, sharedVals);
        }

        var eventModules = new int[events.Length][];
        for (int e = 0; e < events.Length; e++)
            eventModules[e] = Enumerable.Range(0, locals.Count).Where(i => modules[i].InAlphabet[e]).ToArray();

        var domains = sharedValueMaps.Select(m => m.Count).ToArray();
        return new ModularMdpDecomposition(problem, events, isControllable, eventIds, modules, eventModules, domains, maxReward);
    }

    /// <summary>Maps a <see cref="ModularState"/> to its array of local state indices.</summary>
    public int[] StateIndices(ModularState state)
    {
        ArgumentNullException.ThrowIfNull(state);
        var parts = state.ComponentStates;
        if (parts.Length != Modules.Length)
            throw new ArgumentException($"Expected {Modules.Length} components, got {parts.Length}.", nameof(state));
        var idx = new int[Modules.Length];
        for (int i = 0; i < Modules.Length; i++)
        {
            if (!Modules[i].StateIndex.TryGetValue(parts[i], out int s))
                throw new ArgumentException($"Unknown local state {parts[i]} in supervisor {i}.", nameof(state));
            idx[i] = s;
        }
        return idx;
    }

    /// <summary>Evaluates an additive value function V(x) = sum_i weights[i][x_i] at a modular state.</summary>
    public double EvaluateAdditive(ModularState state, double[][] weights)
    {
        var idx = StateIndices(state);
        double sum = 0;
        for (int i = 0; i < idx.Length; i++)
            sum += weights[i][idx[i]];
        return sum;
    }

    /// <summary>Looks up the global event id for an event, if present in the decomposition alphabet.</summary>
    public bool TryGetEventId(AbstractEvent ev, out int eventId) => _eventIds.TryGetValue(ev, out eventId);

    /// <summary>Evaluates the exact 1-step greedy Q(x, a) over the enabled intersection Γ(x) = ∩ Γ_i(x_i),
    /// weighting enabled uncontrollable events Γ(x) ∩ Σ_u uniformly (when <paramref name="uncontrollableWeights"/> is null)
    /// or proportionally to <paramref name="uncontrollableWeights"/>.</summary>
    public (AbstractEvent Event, double Value)[] RankGreedyActions(
        ModularState state,
        double[][] weights,
        double gamma,
        double[]? uncontrollableWeights = null)
    {
        var idx = StateIndices(state);
        var enabled = _problem.GetEnabledEvents(state);
        if (enabled.Count == 0) return [];

        var result = new List<(AbstractEvent Event, double Value)>(enabled.Count);
        var uncontrollable = new List<AbstractEvent>();

        foreach (var ev in enabled)
        {
            if (!ev.IsControllable)
            {
                uncontrollable.Add(ev);
                continue;
            }
            if (!_eventIds.TryGetValue(ev, out int eid)) continue;
            result.Add((ev, TransitionValue(idx, eid, weights, gamma)));
        }

        if (uncontrollable.Count > 0)
        {
            double sumU = 0;
            double totalW = 0;
            foreach (var ev in uncontrollable)
            {
                if (!_eventIds.TryGetValue(ev, out int eid)) continue;
                double w = uncontrollableWeights is null ? 1.0 : uncontrollableWeights[eid];
                sumU += w * TransitionValue(idx, eid, weights, gamma);
                totalW += w;
            }
            if (totalW > 0)
            {
                double avgU = sumU / totalW;
                foreach (var ev in uncontrollable)
                    result.Add((ev, avgU));
            }
        }

        return result
            .OrderByDescending(p => p.Value)
            .ThenBy(p => p.Event.ToString(), StringComparer.Ordinal)
            .ToArray();
    }

    /// <summary>Computes R(x') + gamma * sum_i weights[i][x'_i] for taking event eid from local state tuple idx.</summary>
    public double TransitionValue(int[] idx, int eid, double[][] weights, double gamma)
    {
        double total = 0;
        for (int i = 0; i < Modules.Length; i++)
        {
            int next = Modules[i].InAlphabet[eid] ? Modules[i].Transitions[idx[i]][eid] : idx[i];
            total += Modules[i].Rewards[next] + gamma * weights[i][next];
        }
        return total;
    }

    /// <summary>Computes exact Bellman residual max_x |V(x) - (T V)(x)| and exact max violation max_x ((T V)(x) - V(x))
    /// by walking the reachable modular state space alongside the monolithic model.</summary>
    public (double BellmanResidual, double MaxUnderestimate, double MaxOverestimate, double InitialGap)
        ExactDiagnostics(ISchedulingProblem monolithicProblem, double[][] weights, double gamma, SctMdpModel mono, MviSolution monoSolution)
    {
        var map = new Dictionary<ModularState, AbstractState>
        {
            [_problem.InitialModularState] = monolithicProblem.InitialState
        };
        var stack = new Stack<ModularState>();
        stack.Push(_problem.InitialModularState);
        var table = monolithicProblem.Transitions;

        double maxResidual = 0;
        double maxUnder = 0;
        double maxOver = 0;
        double initialGap = 0;

        while (stack.Count > 0)
        {
            var ms = stack.Pop();
            var gs = map[ms];
            double vw = EvaluateAdditive(ms, weights);

            var ranked = RankGreedyActions(ms, weights, gamma);
            double tv = ranked.Length > 0 ? ranked[0].Value : 0;
            double res = Math.Abs(vw - tv);
            if (res > maxResidual) maxResidual = res;

            if (mono.TryGetIndex(gs, out int mx))
            {
                double vStar = monoSolution.Values[mx];
                double diff = vw - vStar;
                if (diff > maxOver) maxOver = diff;
                if (-diff > maxUnder) maxUnder = -diff;
                if (mx == 0) initialGap = diff;
            }

            foreach (var e in _problem.GetEnabledEvents(ms))
            {
                if (_problem.TryTransition(ms, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    if (table.TryGetValue(gs, out var row) && row.TryGetValue(e, out var gNext))
                    {
                        map[next] = gNext;
                        stack.Push(next);
                    }
                }
            }
        }

        return (maxResidual, maxUnder, maxOver, initialGap);
    }
}
