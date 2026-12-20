using System;
using System.Collections.Generic;
using System.Linq;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Reads the ranked policy of a bisimulation quotient back on concrete states.</summary>
/// <remarks>
/// Action-preserving bisimulation keeps every controllable label, but bisimilar states may enable different
/// uncontrollable events, because all uncontrollable events of a state share one aggregated distribution.
/// The ranking of a concrete state therefore lists the uncontrollable events enabled in that concrete state,
/// each with the quotient's wait value, so that TSG truncation sees exactly the same list as on the original MDP.
/// </remarks>
public static class QuotientPolicy
{
    /// <summary>Ranks the events enabled in a concrete state by their quotient action values.</summary>
    /// <param name="solution">MVI solution of the quotient.</param>
    /// <param name="block">Quotient block of the concrete state.</param>
    /// <param name="enabledEvents">Events enabled in the concrete state.</param>
    public static (AbstractEvent Event, double Value)[] Rank(MviSolution solution, int block,
        IEnumerable<AbstractEvent> enabledEvents)
    {
        ArgumentNullException.ThrowIfNull(solution);
        ArgumentNullException.ThrowIfNull(enabledEvents);
        var model = solution.Model;
        var ids = new Dictionary<AbstractEvent, int>();
        for (int i = 0; i < model.Events.Length; i++) ids[model.Events[i]] = i;

        var list = new List<(AbstractEvent, double)>();
        foreach (var e in enabledEvents)
        {
            if (e.IsControllable)
            {
                if (ids.TryGetValue(e, out int id) && solution.ControllableValue(block, id) is double q)
                    list.Add((e, q));
            }
            else if (solution.UncontrollableValue(block) is double w)
            {
                list.Add((e, w));
            }
        }
        return list.OrderByDescending(p => p.Item2).ThenBy(p => p.Item1.ToString(), StringComparer.Ordinal).ToArray();
    }
}
