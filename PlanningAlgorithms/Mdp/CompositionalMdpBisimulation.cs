using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>A deterministic labelled transition system with a reward on each state (a local supervisor or a partial product).</summary>
internal sealed class LabelledSystem
{
    public required int[] Alphabet { get; init; }
    public required double[] Rewards { get; init; }
    /// <summary>Per state: event id (index in the global event list) to successor.</summary>
    public required Dictionary<int, int>[] Rows { get; init; }
    public required int Initial { get; init; }
    /// <summary>Original local states, for local supervisors only.</summary>
    public object?[]? States { get; init; }
    public int Size => Rewards.Length;
}

/// <summary>Report of a compositional reduction.</summary>
public sealed record CompositionalReductionReport(
    int[] LocalStates,
    int[] ReducedLocalStates,
    int[] IntermediateProductStates,
    int[] IntermediateQuotientStates,
    int ComposedStates,
    int QuotientStates,
    int PeakStates,
    double Milliseconds);

/// <summary>Result of composing reduced local supervisors into an exact quotient of the monolithic SCT-MDP.</summary>
public sealed class CompositionalReduction
{
    internal CompositionalReduction(SctMdpModel composed, BisimulationQuotient quotient,
        CompositionalReductionReport report, ModularStateLookup lookup)
    {
        Composed = composed;
        Quotient = quotient;
        Report = report;
        Lookup = lookup;
    }

    /// <summary>Product of the reduced local supervisors, before the final MDP bisimulation.</summary>
    public SctMdpModel Composed { get; }

    /// <summary>Final exact MDP bisimulation quotient.</summary>
    public BisimulationQuotient Quotient { get; }

    /// <summary>Sizes along the composition.</summary>
    public CompositionalReductionReport Report { get; }

    internal ModularStateLookup Lookup { get; }

    /// <summary>Block of the final quotient for a modular state of the original local supervisors.</summary>
    public int BlockOf(ModularState state) => Quotient.StateToBlock[Lookup.ComposedIndex(state)];
}

/// <summary>Maps modular states to states of the composed product of reduced local supervisors.</summary>
internal sealed class ModularStateLookup
{
    private readonly int[][] _localBlock;
    private readonly Dictionary<string, int> _composed;
    private readonly int _locals;

    public ModularStateLookup(int[][] localBlock, Dictionary<string, int> composed, int locals)
    {
        _localBlock = localBlock;
        _composed = composed;
        _locals = locals;
    }

    public Dictionary<object, int>[] LocalStateIndex { get; set; } = [];

    public int ComposedIndex(ModularState state)
    {
        var parts = state.ComponentStates;
        if (parts.Length != _locals) throw new ArgumentException("Unexpected number of local components.", nameof(state));
        var key = new int[_locals];
        for (int i = 0; i < _locals; i++)
        {
            if (!LocalStateIndex[i].TryGetValue(parts[i], out int s))
                throw new ArgumentException($"Unknown local state {parts[i]} in supervisor {i}.", nameof(state));
            key[i] = _localBlock[i][s];
        }
        return _composed[string.Join(',', key)];
    }
}

/// <summary>Exact compositional reduction of local modular supervisors to the monolithic SCT-MDP quotient.</summary>
/// <remarks>
/// <para>Each local supervisor is first reduced by reward-preserving strong bisimulation, which keeps every event
/// label. Strong bisimulation is a congruence for synchronous composition, so the product of the reduced local
/// supervisors is strongly bisimilar to the product of the original ones, and therefore induces the same MDP.</para>
/// <para>The reduced supervisors are composed incrementally. After each composition step the partial product is
/// reduced again by reward-preserving strong bisimulation, which keeps intermediate state spaces small and is
/// still a congruence for the remaining compositions. Finally an exact MDP bisimulation is applied to the
/// composed system.</para>
/// <para>The reward of a modular state is the number of active tasks of the global supervisor. Shared components
/// are counted once: component positions of different local supervisors that share the same initial state object
/// belong to the same plant or specification, and each such component is owned by its first supervisor.</para>
/// </remarks>
public static class CompositionalMdpBisimulation
{
    /// <summary>Reduces and composes the local supervisors of a modular problem.</summary>
    public static CompositionalReduction Reduce(IModularSchedulingProblem problem, bool incrementalReduction = true,
        BisimulationMode finalMode = BisimulationMode.ActionPreserving)
    {
        ArgumentNullException.ThrowIfNull(problem);
        var timer = Stopwatch.StartNew();
        var locals = problem.LocalSupervisors;
        if (locals.Count == 0) throw new ArgumentException("The problem has no local supervisors.", nameof(problem));

        var events = problem.Events.Concat(locals.SelectMany(l => l.Events)).Distinct()
            .OrderBy(e => e.ToString(), StringComparer.Ordinal).ToArray();
        var ids = new Dictionary<AbstractEvent, int>();
        for (int i = 0; i < events.Length; i++) ids[events[i]] = i;

        var owners = ComponentOwners(locals);
        var systems = new List<LabelledSystem>();
        var localIndex = new Dictionary<object, int>[locals.Count];
        for (int i = 0; i < locals.Count; i++)
            systems.Add(BuildLocal(locals[i], ids, owners[i], out localIndex[i]));

        var localStates = systems.Select(s => s.Size).ToArray();
        var localBlock = new int[locals.Count][];
        var reduced = new List<LabelledSystem>();
        for (int i = 0; i < systems.Count; i++)
        {
            var (block, count) = StrongBisimulation(systems[i]);
            localBlock[i] = block;
            reduced.Add(Quotient(systems[i], block, count));
        }
        var reducedLocalStates = reduced.Select(s => s.Size).ToArray();

        // Compose incrementally, tracking the tuple of reduced local blocks of every product state.
        var current = reduced[0];
        var tupleBlock = new Dictionary<string, int>();
        for (int b = 0; b < current.Size; b++) tupleBlock[b.ToString(System.Globalization.CultureInfo.InvariantCulture)] = b;
        var productSizes = new List<int>();
        var quotientSizes = new List<int>();
        int peak = Math.Max(localStates.Length == 0 ? 0 : localStates.Max(), current.Size);
        for (int i = 1; i < reduced.Count; i++)
        {
            List<(int Left, int Right)> pairs;
            (current, pairs) = Compose(current, reduced[i]);
            productSizes.Add(current.Size);
            peak = Math.Max(peak, current.Size);
            var expanded = new Dictionary<string, int>();
            for (int p = 0; p < pairs.Count; p++)
            {
                var (left, right) = pairs[p];
                foreach (var (key, blk) in tupleBlock)
                    if (blk == left) expanded[key + "," + right.ToString(System.Globalization.CultureInfo.InvariantCulture)] = p;
            }
            tupleBlock = expanded;
            if (incrementalReduction && i < reduced.Count - 1)
            {
                var (block, count) = StrongBisimulation(current);
                current = Quotient(current, block, count);
                foreach (var key in tupleBlock.Keys.ToList()) tupleBlock[key] = block[tupleBlock[key]];
            }
            quotientSizes.Add(current.Size);
        }

        var composed = ToMdp(current, events);
        var quotient = MdpBisimulationReducer.Reduce(composed, finalMode);
        timer.Stop();

        var lookup = new ModularStateLookup(localBlock, tupleBlock, locals.Count) { LocalStateIndex = localIndex };
        var report = new CompositionalReductionReport(localStates, reducedLocalStates, productSizes.ToArray(),
            quotientSizes.ToArray(), composed.StateCount, quotient.QuotientStates, peak, timer.Elapsed.TotalMilliseconds);
        return new CompositionalReduction(composed, quotient, report, lookup);
    }

    private static List<int[]> Renumber(List<int[]> tuples, int[] block)
    {
        // Each old product state maps to a block; keep one tuple per block.
        var result = new Dictionary<int, int[]>();
        for (int s = 0; s < tuples.Count; s++) result.TryAdd(block[s], tuples[s]);
        return Enumerable.Range(0, result.Count).Select(b => result[b]).ToList();
    }

    // owners[i][j] is true when component position j of local supervisor i is counted in its reward.
    private static bool[][] ComponentOwners(IReadOnlyList<DeterministicFiniteAutomaton> locals)
    {
        var positions = new List<(int Local, int Position, AbstractState Initial)>();
        for (int i = 0; i < locals.Count; i++)
        {
            if (locals[i].InitialState is not AbstractCompoundState compound) continue;
            var parts = compound.S.ToArray();
            for (int j = 0; j < parts.Length; j++) positions.Add((i, j, parts[j]));
        }
        var parent = Enumerable.Range(0, positions.Count).ToArray();
        int Find(int x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; }
        for (int a = 0; a < positions.Count; a++)
            for (int b = a + 1; b < positions.Count; b++)
                if (positions[a].Local != positions[b].Local && ReferenceEquals(positions[a].Initial, positions[b].Initial))
                    parent[Find(a)] = Find(b);

        var owners = locals.Select(l => l.InitialState is AbstractCompoundState c
            ? Enumerable.Repeat(true, c.S.Count()).ToArray() : [true]).ToArray();
        var claimed = new HashSet<int>();
        foreach (var (p, k) in positions.Select((p, k) => (p, k)))
        {
            int root = Find(k);
            owners[p.Local][p.Position] = claimed.Add(root);
        }
        return owners;
    }

    private static LabelledSystem BuildLocal(DeterministicFiniteAutomaton supervisor, Dictionary<AbstractEvent, int> ids,
        bool[] owned, out Dictionary<object, int> index)
    {
        var table = supervisor.Transitions.GroupBy(t => t.Origin)
            .ToDictionary(g => g.Key, g => g.ToList());
        index = new Dictionary<object, int>();
        var order = new List<AbstractState>();
        var queue = new Queue<AbstractState>();
        index[supervisor.InitialState] = 0;
        order.Add(supervisor.InitialState);
        queue.Enqueue(supervisor.InitialState);
        while (queue.Count > 0)
        {
            var s = queue.Dequeue();
            if (!table.TryGetValue(s, out var row)) continue;
            foreach (var t in row)
                if (index.TryAdd(t.Destination, order.Count))
                {
                    order.Add(t.Destination);
                    queue.Enqueue(t.Destination);
                }
        }

        var rewards = new double[order.Count];
        var rows = new Dictionary<int, int>[order.Count];
        for (int s = 0; s < order.Count; s++)
        {
            rewards[s] = LocalReward(order[s], owned);
            rows[s] = new Dictionary<int, int>();
            if (table.TryGetValue(order[s], out var row))
                foreach (var t in row) rows[s][ids[t.Trigger]] = index[t.Destination];
        }
        return new LabelledSystem
        {
            Alphabet = supervisor.Events.Select(e => ids[e]).Distinct().Order().ToArray(),
            Rewards = rewards,
            Rows = rows,
            Initial = 0,
            States = order.Cast<object?>().ToArray()
        };
    }

    private static double LocalReward(AbstractState state, bool[] owned)
    {
        if (state is not AbstractCompoundState compound) return owned[0] ? state.ActiveTasks() : 0;
        var parts = compound.S.ToArray();
        double sum = 0;
        for (int j = 0; j < parts.Length; j++)
            if (j < owned.Length && owned[j]) sum += parts[j].ActiveTasks();
        return sum;
    }

    /// <summary>Coarsest reward-preserving strong bisimulation that keeps all event labels.</summary>
    internal static (int[] Block, int Count) StrongBisimulation(LabelledSystem system)
    {
        int n = system.Size;
        var block = new int[n];
        var keys = new Dictionary<string, int>();
        int count = 0;
        for (int s = 0; s < n; s++)
        {
            string key = system.Rewards[s].ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "|" +
                string.Join(',', system.Rows[s].Keys.Order());
            if (!keys.TryGetValue(key, out int id)) keys[key] = id = count++;
            block[s] = id;
        }
        while (true)
        {
            var sigs = new Dictionary<string, int>();
            var next = new int[n];
            int newCount = 0;
            for (int s = 0; s < n; s++)
            {
                string sig = block[s] + "|" + string.Join(',', system.Rows[s].OrderBy(p => p.Key)
                    .Select(p => $"{p.Key}:{block[p.Value]}"));
                if (!sigs.TryGetValue(sig, out int id)) sigs[sig] = id = newCount++;
                next[s] = id;
            }
            // Canonical renumbering by first appearance keeps ids stable across rounds only in count.
            block = Canonical(next);
            if (newCount == count) return (block, count);
            count = newCount;
        }
    }

    private static int[] Canonical(int[] block)
    {
        var map = new Dictionary<int, int>();
        var result = new int[block.Length];
        for (int i = 0; i < block.Length; i++)
        {
            if (!map.TryGetValue(block[i], out int id)) map[block[i]] = id = map.Count;
            result[i] = id;
        }
        return result;
    }

    private static LabelledSystem Quotient(LabelledSystem system, int[] block, int count)
    {
        var rep = new int[count];
        Array.Fill(rep, -1);
        for (int s = 0; s < block.Length; s++)
            if (rep[block[s]] < 0) rep[block[s]] = s;
        var rewards = new double[count];
        var rows = new Dictionary<int, int>[count];
        for (int b = 0; b < count; b++)
        {
            rewards[b] = system.Rewards[rep[b]];
            rows[b] = system.Rows[rep[b]].ToDictionary(p => p.Key, p => block[p.Value]);
        }
        return new LabelledSystem
        {
            Alphabet = system.Alphabet,
            Rewards = rewards,
            Rows = rows,
            Initial = block[system.Initial]
        };
    }

    // Synchronous composition: an event is enabled when every component whose alphabet contains it enables it.
    private static (LabelledSystem, List<(int, int)>) Compose(LabelledSystem a, LabelledSystem b)
    {
        var alphabetA = a.Alphabet.ToHashSet();
        var alphabetB = b.Alphabet.ToHashSet();
        var alphabet = alphabetA.Union(alphabetB).Order().ToArray();
        var index = new Dictionary<(int, int), int> { [(a.Initial, b.Initial)] = 0 };
        var pairs = new List<(int, int)> { (a.Initial, b.Initial) };
        var rows = new List<Dictionary<int, int>>();
        for (int h = 0; h < pairs.Count; h++)
        {
            var (x, y) = pairs[h];
            var row = new Dictionary<int, int>();
            foreach (int e in alphabet)
            {
                int nx = x, ny = y;
                if (alphabetA.Contains(e) && !a.Rows[x].TryGetValue(e, out nx)) continue;
                if (alphabetB.Contains(e) && !b.Rows[y].TryGetValue(e, out ny)) continue;
                if (!index.TryGetValue((nx, ny), out int id))
                {
                    id = pairs.Count;
                    index[(nx, ny)] = id;
                    pairs.Add((nx, ny));
                }
                row[e] = id;
            }
            rows.Add(row);
        }
        var system = new LabelledSystem
        {
            Alphabet = alphabet,
            Rewards = pairs.Select(p => a.Rewards[p.Item1] + b.Rewards[p.Item2]).ToArray(),
            Rows = rows.ToArray(),
            Initial = 0
        };
        return (system, pairs);
    }

    private static SctMdpModel ToMdp(LabelledSystem system, AbstractEvent[] events)
    {
        int n = system.Size;
        var ce = new int[n][];
        var cn = new int[n][];
        var ue = new int[n][];
        var un = new int[n][];
        var labels = new string[n];
        for (int s = 0; s < n; s++)
        {
            var c = system.Rows[s].Where(p => events[p.Key].IsControllable).OrderBy(p => p.Key).ToList();
            var u = system.Rows[s].Where(p => !events[p.Key].IsControllable).OrderBy(p => p.Key).ToList();
            ce[s] = c.Select(p => p.Key).ToArray();
            cn[s] = c.Select(p => p.Value).ToArray();
            ue[s] = u.Select(p => p.Key).ToArray();
            un[s] = u.Select(p => p.Value).ToArray();
            labels[s] = s.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        return new SctMdpModel(events, events.Select(e => !e.IsControllable).ToArray(), system.Rewards, labels,
            ce, cn, ue, un, null, null);
    }
}
