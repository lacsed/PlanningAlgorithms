using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

namespace PlanningAlgorithms.Mdp;

/// <summary>Which action information a bisimulation keeps.</summary>
public enum BisimulationMode
{
    /// <summary>Keeps every controllable event label, so <c>Q*(x, a)</c> is preserved for each labelled action.</summary>
    ActionPreserving,

    /// <summary>Forgets controllable labels and keeps only the multiset of controllable successor blocks.
    /// Preserves <c>V*</c> and the optimal value, but not the identity of the optimal controllable event.</summary>
    LabelAbstracting
}

/// <summary>Quotient MDP of an exact bisimulation, with the map from original states to blocks.</summary>
public sealed class BisimulationQuotient
{
    internal BisimulationQuotient(SctMdpModel original, SctMdpModel quotient, int[] stateToBlock,
        BisimulationMode mode, int rounds, double milliseconds)
    {
        Original = original;
        Quotient = quotient;
        StateToBlock = stateToBlock;
        Mode = mode;
        RefinementRounds = rounds;
        ReductionMilliseconds = milliseconds;
    }

    /// <summary>Model that was reduced.</summary>
    public SctMdpModel Original { get; }

    /// <summary>Reduced MDP whose states are bisimulation blocks.</summary>
    public SctMdpModel Quotient { get; }

    /// <summary>Block of every original state.</summary>
    public int[] StateToBlock { get; }

    /// <summary>Mode used to compute the partition.</summary>
    public BisimulationMode Mode { get; }

    /// <summary>Number of refinement rounds.</summary>
    public int RefinementRounds { get; }

    /// <summary>Wall-clock reduction time in milliseconds.</summary>
    public double ReductionMilliseconds { get; }

    /// <summary>Number of states before reduction.</summary>
    public int OriginalStates => Original.StateCount;

    /// <summary>Number of blocks.</summary>
    public int QuotientStates => Quotient.StateCount;

    /// <summary>Percentage of states removed.</summary>
    public double ReductionPercent => OriginalStates == 0 ? 0 : 100.0 * (OriginalStates - QuotientStates) / OriginalStates;
}

/// <summary>Exact MDP bisimulation by partition refinement (Givan, Dean and Greig, 2003), adapted to the SCT mapping.</summary>
/// <remarks>
/// <para>Two states are bisimilar when they have the same reward, the same enabled controllable events
/// (action-preserving mode) and, for every action, the same aggregated probability of moving to every block.
/// The uncontrollable events of a state form a single aggregated action.</para>
/// <para>Because the reward depends only on the successor, preserving it on every state also preserves the
/// successor rewards appearing in <c>Q*</c>. The initial partition groups states by reward, enabled controllable
/// labels and presence of an uncontrollable event; refinement splits states that differ in a controllable
/// successor block or in the uncontrollable distribution over blocks.</para>
/// </remarks>
public static class MdpBisimulationReducer
{
    /// <summary>Computes the coarsest bisimulation and its quotient MDP.</summary>
    public static BisimulationQuotient Reduce(SctMdpModel model, BisimulationMode mode = BisimulationMode.ActionPreserving,
        double rewardTolerance = 0)
    {
        ArgumentNullException.ThrowIfNull(model);
        var timer = Stopwatch.StartNew();
        var (block, count, rounds) = Partition(model, mode, rewardTolerance);
        var quotient = BuildQuotient(model, block, count);
        timer.Stop();
        return new BisimulationQuotient(model, quotient, block, mode, rounds, timer.Elapsed.TotalMilliseconds);
    }

    /// <summary>Computes only the block map.</summary>
    public static (int[] Block, int Count, int Rounds) Partition(SctMdpModel model, BisimulationMode mode,
        double rewardTolerance = 0)
    {
        int n = model.StateCount;
        // Initial partition by reward (exact, or bucketed by tolerance), controllable signature and wait flag.
        var keys = new Dictionary<string, int>();
        var block = new int[n];
        int count = 0;
        for (int x = 0; x < n; x++)
        {
            string reward = rewardTolerance > 0
                ? Math.Round(model.Rewards[x] / rewardTolerance).ToString(System.Globalization.CultureInfo.InvariantCulture)
                : model.Rewards[x].ToString("R", System.Globalization.CultureInfo.InvariantCulture);
            string actions = mode == BisimulationMode.ActionPreserving
                ? string.Join(',', model.ControllableEvents[x])
                : model.ControllableEvents[x].Length.ToString(System.Globalization.CultureInfo.InvariantCulture);
            string key = $"{reward}|{actions}|{model.UncontrollableNext[x].Length > 0}";
            if (!keys.TryGetValue(key, out int id))
            {
                id = count++;
                keys[key] = id;
            }
            block[x] = id;
        }

        int rounds = 0;
        var signatures = new Dictionary<string, int>();
        var next = new int[n];
        while (true)
        {
            rounds++;
            signatures.Clear();
            int newCount = 0;
            for (int x = 0; x < n; x++)
            {
                string sig = Signature(model, block, x, mode);
                if (!signatures.TryGetValue(sig, out int id))
                {
                    id = newCount++;
                    signatures[sig] = id;
                }
                next[x] = id;
            }
            (block, next) = (next, block);
            if (newCount == count) return (Canonical(block, count), count, rounds);
            count = newCount;
        }
    }

    private static string Signature(SctMdpModel model, int[] block, int x, BisimulationMode mode)
    {
        var sb = new System.Text.StringBuilder();
        sb.Append(block[x]).Append('|');
        var events = model.ControllableEvents[x];
        var succ = model.ControllableNext[x];
        if (mode == BisimulationMode.ActionPreserving)
        {
            for (int i = 0; i < events.Length; i++) sb.Append(events[i]).Append(':').Append(block[succ[i]]).Append(',');
        }
        else
        {
            var targets = succ.Select(y => block[y]).Order().ToArray();
            foreach (int t in targets) sb.Append(t).Append(',');
        }
        sb.Append('|');
        var u = model.UncontrollableNext[x];
        if (u.Length > 0)
        {
            foreach (var g in u.Select(y => block[y]).GroupBy(b => b).OrderBy(g => g.Key))
                sb.Append(g.Key).Append(':').Append(g.Count()).Append('/').Append(u.Length).Append(',');
        }
        return sb.ToString();
    }

    // Renumber blocks by first appearance so that the initial block is 0 when state 0 is first.
    private static int[] Canonical(int[] block, int count)
    {
        var map = new Dictionary<int, int>();
        var result = new int[block.Length];
        for (int i = 0; i < block.Length; i++)
        {
            if (!map.TryGetValue(block[i], out int id))
            {
                id = map.Count;
                map[block[i]] = id;
            }
            result[i] = id;
        }
        _ = count;
        return result;
    }

    internal static SctMdpModel BuildQuotient(SctMdpModel model, int[] block, int count)
    {
        var rep = new int[count];
        Array.Fill(rep, -1);
        for (int x = 0; x < block.Length; x++)
            if (rep[block[x]] < 0) rep[block[x]] = x;

        var rewards = new double[count];
        var labels = new string[count];
        var ce = new int[count][];
        var cn = new int[count][];
        var ue = new int[count][];
        var un = new int[count][];
        var members = new int[count];
        foreach (int b in block) members[b]++;
        for (int b = 0; b < count; b++)
        {
            int x = rep[b];
            rewards[b] = model.Rewards[x];
            labels[b] = members[b] == 1 ? model.Labels[x] : $"{{{model.Labels[x]}|+{members[b] - 1}}}";
            ce[b] = model.ControllableEvents[x];
            cn[b] = model.ControllableNext[x].Select(y => block[y]).ToArray();
            ue[b] = model.UncontrollableEvents[x];
            un[b] = model.UncontrollableNext[x].Select(y => block[y]).ToArray();
        }
        return new SctMdpModel(model.Events, model.Uncontrollable, rewards, labels, ce, cn, ue, un, null, null);
    }
}
