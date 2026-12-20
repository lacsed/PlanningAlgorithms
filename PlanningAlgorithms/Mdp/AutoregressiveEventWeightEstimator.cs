using System;
using System.Collections.Generic;
using System.Linq;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Signal used to update uncontrollable event weights online.</summary>
public enum WeightUpdateMode
{
    /// <summary>Online Bradley-Terry / Plackett-Luce autoregressive gradient step on competing-risks races.</summary>
    CompetingRisksRace,

    /// <summary>Autoregressive EWMA of observed processing durations with inverse-duration hazard rates.</summary>
    DurationEwma,

    /// <summary>Blends competing-risks race log-weights with duration EWMA inverse-duration rates.</summary>
    Hybrid
}

/// <summary>Configuration for <see cref="AutoregressiveEventWeightEstimator"/>.</summary>
public sealed record AdaptiveWeightConfig(
    WeightUpdateMode Mode = WeightUpdateMode.Hybrid,
    double LearningRate = 0.25,
    double DecayRate = 0.02,
    double DurationAlpha = 0.30,
    double HybridDurationWeight = 0.5,
    double MinWeight = 1e-3,
    double MaxWeight = 1e3,
    double ReplanThreshold = 0.08,
    int MinObservationsBetweenReplans = 2,
    int MaxObservationsBetweenReplans = 0);

/// <summary>
/// Online autoregressive estimator for uncontrollable event weights <c>w_e</c> (<c>e in Sigma_u</c>),
/// defining transition probabilities <c>P(e | x) = w_e / sum_{e' in Γ(x) ∩ Σ_u} w_{e'}</c>.
/// </summary>
public sealed class AutoregressiveEventWeightEstimator
{
    private readonly AbstractEvent[] _events;
    private readonly int[] _uncontrollableIds;
    private readonly Dictionary<AbstractEvent, int> _eventIds;
    private readonly AdaptiveWeightConfig _config;
    private readonly double _minLogWeight;
    private readonly double _maxLogWeight;

    private readonly double[] _weights;
    private readonly double[] _lastReplanWeights;
    private readonly double[] _theta;
    private readonly double[] _ewmaDuration;
    private readonly int[] _observationCounts;

    private int _totalObservations;
    private int _observationsSinceReplan;

    /// <summary>Initializes an estimator over the given global event alphabet.</summary>
    public AutoregressiveEventWeightEstimator(
        IReadOnlyList<AbstractEvent> events,
        AdaptiveWeightConfig? config = null,
        double[]? initialWeights = null)
    {
        ArgumentNullException.ThrowIfNull(events);
        _config = config ?? new AdaptiveWeightConfig();
        if (_config.MinWeight <= 0 || _config.MaxWeight <= _config.MinWeight)
            throw new ArgumentOutOfRangeException(nameof(config), "MinWeight must be positive and less than MaxWeight.");
        if (_config.LearningRate < 0 || _config.DecayRate is < 0 or >= 1)
            throw new ArgumentOutOfRangeException(nameof(config), "Invalid learning or decay rate.");
        if (_config.DurationAlpha is <= 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(config), "DurationAlpha must lie in (0, 1].");
        if (_config.HybridDurationWeight is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(config), "HybridDurationWeight must lie in [0, 1].");

        _events = events.ToArray();
        _eventIds = new Dictionary<AbstractEvent, int>(_events.Length);
        var uList = new List<int>();
        for (int i = 0; i < _events.Length; i++)
        {
            _eventIds[_events[i]] = i;
            if (!_events[i].IsControllable) uList.Add(i);
        }
        _uncontrollableIds = uList.ToArray();

        _minLogWeight = Math.Log(_config.MinWeight);
        _maxLogWeight = Math.Log(_config.MaxWeight);

        int n = _events.Length;
        _weights = new double[n];
        _lastReplanWeights = new double[n];
        _theta = new double[n];
        _ewmaDuration = new double[n];
        _observationCounts = new int[n];

        for (int i = 0; i < n; i++)
        {
            _weights[i] = 1.0;
            _ewmaDuration[i] = double.NaN;
        }

        if (initialWeights is not null)
        {
            if (initialWeights.Length != n)
                throw new ArgumentException($"Expected {n} initial weights, got {initialWeights.Length}.", nameof(initialWeights));
            foreach (int e in _uncontrollableIds)
            {
                double w = initialWeights[e];
                if (!double.IsFinite(w) || w <= 0)
                    throw new ArgumentOutOfRangeException(nameof(initialWeights), "Initial weights must be finite and positive.");
                _weights[e] = Math.Clamp(w, _config.MinWeight, _config.MaxWeight);
            }
            NormalizeGeometricMean(_weights);
        }

        foreach (int e in _uncontrollableIds)
            _theta[e] = Math.Log(_weights[e]);

        Array.Copy(_weights, _lastReplanWeights, n);
    }

    /// <summary>Configuration in use.</summary>
    public AdaptiveWeightConfig Config => _config;

    /// <summary>Total number of uncontrollable event observations processed.</summary>
    public int TotalObservations => _totalObservations;

    /// <summary>Observations since the last <see cref="MarkReplanned"/> call.</summary>
    public int ObservationsSinceReplan => _observationsSinceReplan;

    /// <summary>Current positive event weights (geometric mean over uncontrollable events is 1).</summary>
    public ReadOnlySpan<double> Weights => _weights;

    /// <summary>Maximum relative change across all uncontrollable weights since the last replan.</summary>
    public double MaxRelativeChange
    {
        get
        {
            double max = 0;
            foreach (int e in _uncontrollableIds)
            {
                double prev = _lastReplanWeights[e];
                double rel = Math.Abs(_weights[e] - prev) / Math.Max(1e-9, prev);
                if (rel > max) max = rel;
            }
            return max;
        }
    }

    /// <summary>Returns a copy of the current weights array.</summary>
    public double[] GetWeightsCopy()
    {
        var copy = new double[_weights.Length];
        Array.Copy(_weights, copy, _weights.Length);
        return copy;
    }

    /// <summary>Returns a snapshot dictionary of current weights for all uncontrollable events.</summary>
    public Dictionary<AbstractEvent, double> GetUncontrollableWeightMap()
    {
        var map = new Dictionary<AbstractEvent, double>(_uncontrollableIds.Length);
        foreach (int e in _uncontrollableIds)
            map[_events[e]] = _weights[e];
        return map;
    }

/// <summary>
    /// Computes absolute continuous-time hazard rates <c>lambda_e = 1 / d_e</c> (<c>time^-1</c>) for every event,
    /// combining online EWMA duration estimates and/or competing-risks race log-weights with nominal fallback durations.
    /// </summary>
    public double[] GetEstimatedRates(double[] nominalDurations, double minDuration = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(nominalDurations);
        if (nominalDurations.Length != _events.Length)
            throw new ArgumentException(
                $"Expected {_events.Length} nominal durations, got {nominalDurations.Length}.",
                nameof(nominalDurations));
        if (!double.IsFinite(minDuration) || minDuration <= 0)
            throw new ArgumentOutOfRangeException(nameof(minDuration), "Minimum duration must be finite and positive.");

        var rates = new double[_events.Length];
        if (_uncontrollableIds.Length == 0) return rates;

        double minRate = 1e-6;
        double maxRate = 1.0 / minDuration;

        // Compute effective per-event duration estimate (falling back to nominal duration if unobserved).
        var effRate = new double[_events.Length];
        double logRateSum = 0;
        foreach (int e in _uncontrollableIds)
        {
            double nom = double.IsFinite(nominalDurations[e]) && nominalDurations[e] > 0
                ? Math.Max(minDuration, nominalDurations[e])
                : 1.0;
            double dur = !double.IsNaN(_ewmaDuration[e])
                ? Math.Max(minDuration, _ewmaDuration[e])
                : nom;
            double r = Math.Clamp(1.0 / dur, minRate, maxRate);
            effRate[e] = r;
            logRateSum += Math.Log(r);
        }

        double meanLogRate = logRateSum / _uncontrollableIds.Length;
        double geoMeanRate = Math.Exp(meanLogRate);

        if (_config.Mode == WeightUpdateMode.DurationEwma)
        {
            foreach (int e in _uncontrollableIds)
                rates[e] = effRate[e];
            return rates;
        }

        if (_config.Mode == WeightUpdateMode.CompetingRisksRace)
        {
            foreach (int e in _uncontrollableIds)
                rates[e] = Math.Clamp(geoMeanRate * _weights[e], minRate, maxRate);
            return rates;
        }

        // Hybrid: geometric blend in log-rate space preserving absolute time scale.
        double blend = _config.HybridDurationWeight;
        foreach (int e in _uncontrollableIds)
        {
            double logDurRate = Math.Log(effRate[e]);
            double logRaceRate = meanLogRate + _theta[e];
            rates[e] = Math.Clamp(Math.Exp(blend * logDurRate + (1.0 - blend) * logRaceRate), minRate, maxRate);
        }
        return rates;
    }

    /// <summary>Computes the maximum relative change between two uncontrollable hazard rate vectors.</summary>
    public double MaxRelativeRateChange(double[] currentRates, double[] previousRates)
    {
        ArgumentNullException.ThrowIfNull(currentRates);
        ArgumentNullException.ThrowIfNull(previousRates);
        double max = 0;
        foreach (int e in _uncontrollableIds)
        {
            double prev = previousRates[e];
            double rel = Math.Abs(currentRates[e] - prev) / Math.Max(1e-9, prev);
            if (rel > max) max = rel;
        }
        return max;
    }

    /// <summary>Returns true when absolute hazard rate drift justifies warm-start SMDP replanning.</summary>
    public bool ShouldReplanForRates(double[] currentRates, double[] lastReplanRates, out double maxRelativeShift)
    {
        maxRelativeShift = MaxRelativeRateChange(currentRates, lastReplanRates);
        if (_observationsSinceReplan < _config.MinObservationsBetweenReplans)
            return false;

        if (maxRelativeShift >= _config.ReplanThreshold)
            return true;

        if (_config.MaxObservationsBetweenReplans > 0 &&
            _observationsSinceReplan >= _config.MaxObservationsBetweenReplans &&
            maxRelativeShift > 1e-6)
            return true;

        return false;
    }

    /// <summary>Returns the EWMA duration estimate for an event, or NaN if unobserved.</summary>
    public double GetEstimatedDuration(int eventId) => _ewmaDuration[eventId];

    /// <summary>Returns the number of times an event has been observed.</summary>
    public int GetObservationCount(int eventId) => _observationCounts[eventId];

    /// <summary>Predicts normalized probabilities for a set of enabled uncontrollable events.</summary>
    public double[] PredictedProbabilities(ReadOnlySpan<int> enabledUncontrollableIds)
    {
        var probs = new double[enabledUncontrollableIds.Length];
        double total = 0;
        for (int i = 0; i < enabledUncontrollableIds.Length; i++)
            total += _weights[enabledUncontrollableIds[i]];
        if (total <= 0)
        {
            double unif = enabledUncontrollableIds.Length > 0 ? 1.0 / enabledUncontrollableIds.Length : 0;
            Array.Fill(probs, unif);
            return probs;
        }
        double inv = 1.0 / total;
        for (int i = 0; i < enabledUncontrollableIds.Length; i++)
            probs[i] = _weights[enabledUncontrollableIds[i]] * inv;
        return probs;
    }

    /// <summary>Records an observed uncontrollable event by <see cref="AbstractEvent"/>.</summary>
    public void ObserveUncontrollable(
        AbstractEvent winner,
        IEnumerable<AbstractEvent> enabledUncontrollables,
        double? observedDuration = null)
    {
        if (!_eventIds.TryGetValue(winner, out int winnerId)) return;
        var ids = new List<int>();
        foreach (var ev in enabledUncontrollables)
            if (_eventIds.TryGetValue(ev, out int id) && !_events[id].IsControllable)
                ids.Add(id);
        ObserveUncontrollable(winnerId, ids.ToArray(), observedDuration);
    }

    /// <summary>Records an observed uncontrollable event winning among <paramref name="enabledUncontrollableIds"/>.</summary>
    public void ObserveUncontrollable(
        int winnerEventId,
        ReadOnlySpan<int> enabledUncontrollableIds,
        double? observedDuration = null)
    {
        if ((uint)winnerEventId >= (uint)_events.Length || _events[winnerEventId].IsControllable)
            return;

        _observationCounts[winnerEventId]++;
        _totalObservations++;
        _observationsSinceReplan++;

        // 1. Competing-risks race autoregressive log-weight update (online Bradley-Terry / Plackett-Luce).
        if (enabledUncontrollableIds.Length >= 2 &&
            (_config.Mode == WeightUpdateMode.CompetingRisksRace || _config.Mode == WeightUpdateMode.Hybrid))
        {
            double maxTheta = double.NegativeInfinity;
            for (int i = 0; i < enabledUncontrollableIds.Length; i++)
            {
                double t = _theta[enabledUncontrollableIds[i]];
                if (t > maxTheta) maxTheta = t;
            }

            double z = 0;
            for (int i = 0; i < enabledUncontrollableIds.Length; i++)
                z += Math.Exp(_theta[enabledUncontrollableIds[i]] - maxTheta);

            double oneMinusDecay = 1.0 - _config.DecayRate;
            double eta = _config.LearningRate;
            for (int i = 0; i < enabledUncontrollableIds.Length; i++)
            {
                int e = enabledUncontrollableIds[i];
                double p = Math.Exp(_theta[e] - maxTheta) / z;
                double indicator = e == winnerEventId ? 1.0 : 0.0;
                double nextTheta = oneMinusDecay * _theta[e] + eta * (indicator - p);
                _theta[e] = Math.Clamp(nextTheta, _minLogWeight, _maxLogWeight);
            }

            RecenterLogWeights(_theta);
        }

        // 2. Duration EWMA update.
        if (observedDuration is double d && double.IsFinite(d) && d > 0 &&
            (_config.Mode == WeightUpdateMode.DurationEwma || _config.Mode == WeightUpdateMode.Hybrid))
        {
            if (double.IsNaN(_ewmaDuration[winnerEventId]))
                _ewmaDuration[winnerEventId] = d;
            else
                _ewmaDuration[winnerEventId] = (1.0 - _config.DurationAlpha) * _ewmaDuration[winnerEventId] + _config.DurationAlpha * d;
        }

        RecomputeEffectiveWeights();
    }

    /// <summary>Returns true when weight drift justifies warm-start replanning.</summary>
    public bool ShouldReplan()
    {
        if (_observationsSinceReplan < _config.MinObservationsBetweenReplans)
            return false;

        double shift = MaxRelativeChange;
        if (shift >= _config.ReplanThreshold)
            return true;

        if (_config.MaxObservationsBetweenReplans > 0 &&
            _observationsSinceReplan >= _config.MaxObservationsBetweenReplans &&
            shift > 1e-6)
            return true;

        return false;
    }

    /// <summary>Records that the policy has been replanned using the current weights.</summary>
    public void MarkReplanned()
    {
        Array.Copy(_weights, _lastReplanWeights, _weights.Length);
        _observationsSinceReplan = 0;
    }

    private void RecomputeEffectiveWeights()
    {
        if (_uncontrollableIds.Length == 0) return;

        if (_config.Mode == WeightUpdateMode.CompetingRisksRace)
        {
            foreach (int e in _uncontrollableIds)
                _weights[e] = Math.Clamp(Math.Exp(_theta[e]), _config.MinWeight, _config.MaxWeight);
            NormalizeGeometricMean(_weights);
            return;
        }

        // Compute normalized duration-based inverse-rate weights.
        double logDurSum = 0;
        int durCount = 0;
        foreach (int e in _uncontrollableIds)
        {
            if (!double.IsNaN(_ewmaDuration[e]))
            {
                logDurSum += Math.Log(1.0 / Math.Max(1e-6, _ewmaDuration[e]));
                durCount++;
            }
        }
        double meanLogRate = durCount > 0 ? logDurSum / durCount : 0.0;

        if (_config.Mode == WeightUpdateMode.DurationEwma)
        {
            foreach (int e in _uncontrollableIds)
            {
                double logRate = !double.IsNaN(_ewmaDuration[e])
                    ? Math.Log(1.0 / Math.Max(1e-6, _ewmaDuration[e])) - meanLogRate
                    : 0.0;
                _weights[e] = Math.Clamp(Math.Exp(logRate), _config.MinWeight, _config.MaxWeight);
            }
            NormalizeGeometricMean(_weights);
            return;
        }

        // Hybrid: geometric blend of duration-based rate weight and competing-risks race weight.
        double beta = _config.HybridDurationWeight;
        foreach (int e in _uncontrollableIds)
        {
            double logDur = !double.IsNaN(_ewmaDuration[e])
                ? Math.Log(1.0 / Math.Max(1e-6, _ewmaDuration[e])) - meanLogRate
                : 0.0;
            double logRace = _theta[e];
            double combined = durCount > 0 ? beta * logDur + (1.0 - beta) * logRace : logRace;
            _weights[e] = Math.Clamp(Math.Exp(combined), _config.MinWeight, _config.MaxWeight);
        }
        NormalizeGeometricMean(_weights);
    }

    private void RecenterLogWeights(double[] logWeights)
    {
        if (_uncontrollableIds.Length == 0) return;
        double sum = 0;
        foreach (int e in _uncontrollableIds) sum += logWeights[e];
        double mean = sum / _uncontrollableIds.Length;
        foreach (int e in _uncontrollableIds)
            logWeights[e] = Math.Clamp(logWeights[e] - mean, _minLogWeight, _maxLogWeight);
    }

    private void NormalizeGeometricMean(double[] weights)
    {
        if (_uncontrollableIds.Length == 0) return;
        double logSum = 0;
        foreach (int e in _uncontrollableIds) logSum += Math.Log(Math.Max(_config.MinWeight, weights[e]));
        double scale = Math.Exp(-logSum / _uncontrollableIds.Length);
        foreach (int e in _uncontrollableIds)
            weights[e] = Math.Clamp(weights[e] * scale, _config.MinWeight, _config.MaxWeight);
    }
}
