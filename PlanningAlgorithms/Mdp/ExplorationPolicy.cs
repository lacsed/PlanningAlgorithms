using System;
using System.Collections.Generic;
using System.Linq;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Distribution used to choose among enabled events during training.</summary>
public enum ExplorationPolicyKind
{
    /// <summary>Mix uniform exploration with uniform selection among the maximizers.</summary>
    EpsilonGreedy,
    /// <summary>Sample in proportion to the Boltzmann weights of the action values.</summary>
    Softmax
}

/// <summary>An episode-indexed behavior policy shared by sampling and Expected SARSA.</summary>
public sealed class ExplorationPolicy
{
    private readonly ExplorationPolicyKind _kind;
    private readonly double _initialEpsilon, _minEpsilon, _epsilonDecay, _temperature, _temperatureDecay;

    /// <summary>Creates a policy. Episode zero uses the initial parameters; each decay is a multiplier.</summary>
    /// <remarks>Temperature follows the epsilon decay unless a separate multiplier is supplied.</remarks>
    public ExplorationPolicy(ExplorationPolicyKind kind = ExplorationPolicyKind.EpsilonGreedy,
        double initialEpsilon = 0.35, double minEpsilon = 0.02, double epsilonDecay = 0.99,
        double softmaxTemperature = 2.0, double? temperatureDecay = null)
    {
        if (!Enum.IsDefined(kind)) throw new ArgumentOutOfRangeException(nameof(kind));
        if (initialEpsilon is not (>= 0 and <= 1)) throw new ArgumentOutOfRangeException(nameof(initialEpsilon));
        if (minEpsilon is not (>= 0 and <= 1)) throw new ArgumentOutOfRangeException(nameof(minEpsilon));
        if (epsilonDecay is not (>= 0 and <= 1)) throw new ArgumentOutOfRangeException(nameof(epsilonDecay));
        if (temperatureDecay is not (null or (>= 0 and <= 1))) throw new ArgumentOutOfRangeException(nameof(temperatureDecay));
        if (!double.IsFinite(softmaxTemperature) || softmaxTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(softmaxTemperature));

        _kind = kind;
        _initialEpsilon = initialEpsilon;
        _minEpsilon = Math.Min(initialEpsilon, minEpsilon);
        _epsilonDecay = epsilonDecay;
        _temperature = softmaxTemperature;
        _temperatureDecay = temperatureDecay ?? epsilonDecay;
    }

    /// <summary>Samples one enabled event from the same distribution used for the expected TD target.</summary>
    public AbstractEvent SelectAction(IReadOnlyList<AbstractEvent> enabledActions,
        Func<AbstractEvent, double> qValueLookup, int episode, Random rng)
    {
        ArgumentNullException.ThrowIfNull(rng);
        if (enabledActions.Count == 0) throw new InvalidOperationException("No actions are enabled.");
        if (enabledActions.Count == 1) return enabledActions[0];

        var probabilities = GetActionProbabilities(enabledActions, qValueLookup, episode);
        double draw = rng.NextDouble();
        AbstractEvent last = enabledActions[0];
        foreach (var (action, probability) in probabilities)
        {
            if (probability > 0) last = action;
            draw -= probability;
            if (draw < 0) return action;
        }
        return last; // Rounding may leave a tiny gap below one.
    }

    /// <summary>Gets normalized probabilities, or an empty distribution for a terminal state.</summary>
    public IReadOnlyDictionary<AbstractEvent, double> GetActionProbabilities(IReadOnlyList<AbstractEvent> enabledActions,
        Func<AbstractEvent, double> qValueLookup, int episode)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(episode);
        var values = enabledActions.ToDictionary(action => action, qValueLookup);
        if (values.Count == 0) return values;
        double best = values.Values.Max();
        if (_kind == ExplorationPolicyKind.EpsilonGreedy)
        {
            // Decay only the excess above the floor, so exploration tapers smoothly.
            double epsilon = _minEpsilon + (_initialEpsilon - _minEpsilon) * Math.Pow(_epsilonDecay, episode);
            double exploit = (1 - epsilon) / values.Values.Count(q => q == best);
            foreach (var action in enabledActions)
                values[action] = epsilon / values.Count + (values[action] == best ? exploit : 0);
        }
        else
        {
            // Shifting by the maximum keeps the largest weight at one even for a very cold policy.
            double tau = Math.Max(double.Epsilon, _temperature * Math.Pow(_temperatureDecay, episode));
            double sum = 0;
            foreach (var action in enabledActions)
            {
                double weight = Math.Exp((values[action] - best) / tau);
                values[action] = weight;
                sum += weight;
            }
            foreach (var action in enabledActions) values[action] /= sum;
        }
        return values;
    }
}
