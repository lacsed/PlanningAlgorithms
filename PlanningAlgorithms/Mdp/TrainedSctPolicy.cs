using System;
using System.Collections.Generic;
using System.Linq;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Greedy event policy for the supervisor, order and timing model used in training.</summary>
public sealed class TrainedSctPolicy
{
    private readonly Dictionary<MdpStateKey, Dictionary<AbstractEvent, double>> _values;
    private readonly Lazy<Dictionary<string, Dictionary<AbstractEvent, double>>> _byName;
    private readonly Random _rng;

    internal TrainedSctPolicy(Dictionary<MdpStateKey, Dictionary<AbstractEvent, double>> values, int seed)
    {
        _values = values;
        _byName = new(() => values.ToDictionary(p => p.Key.ToString(), p => p.Value, StringComparer.Ordinal));
        _rng = new Random(seed);
    }

    /// <summary>Returns the learned value, or zero for an unknown state or event.</summary>
    /// <remarks>Where a completion was learned, enabled actions with no completed suffix have value
    /// negative infinity. Elsewhere the policy retains the optimistic TD estimates.</remarks>
    /// <param name="stateKey">The string representation of <see cref="SctMdpEnvironment.CurrentStateKey"/>.</param>
    /// <param name="action">Event to look up.</param>
    public double GetActionValue(string stateKey, AbstractEvent action) =>
        _byName.Value.GetValueOrDefault(stateKey)?.GetValueOrDefault(action) ?? 0;

    /// <summary>Maximizes the learned value, breaking ties by ordinal event name or by seeded sampling.</summary>
    public AbstractEvent SelectAction(string stateKey, IReadOnlyList<AbstractEvent> enabledEvents,
        bool breakTiesDeterministically = true) =>
        Select(_byName.Value.GetValueOrDefault(stateKey), enabledEvents, breakTiesDeterministically);

    /// <summary>Chooses a deterministic greedy action without advancing the environment.</summary>
    public AbstractEvent SelectAction(SctMdpEnvironment env)
    {
        ArgumentNullException.ThrowIfNull(env);
        return Select(_values.GetValueOrDefault(env.CurrentStateKey), env.EnabledActions, true);
    }

    private AbstractEvent Select(Dictionary<AbstractEvent, double>? row, IReadOnlyList<AbstractEvent> enabled,
        bool deterministic)
    {
        ArgumentNullException.ThrowIfNull(enabled);
        if (enabled.Count == 0) throw new InvalidOperationException("No actions are enabled.");
        var best = enabled[0];
        double maximum = row?.GetValueOrDefault(best) ?? 0;
        int ties = 1;
        for (int i = 1; i < enabled.Count; i++)
        {
            var action = enabled[i];
            double value = row?.GetValueOrDefault(action) ?? 0;
            if (value > maximum)
            {
                best = action;
                maximum = value;
                ties = 1;
            }
            else if (value == maximum && (deterministic
                ? string.CompareOrdinal(action.ToString(), best.ToString()) < 0
                : _rng.Next(++ties) == 0))
                best = action;
        }
        return best;
    }
}
