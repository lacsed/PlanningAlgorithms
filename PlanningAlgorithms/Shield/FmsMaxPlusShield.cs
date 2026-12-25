using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;

namespace PlanningAlgorithms.Shield;

/// <summary>
/// Event-level max-plus sustainable-rate + UltraDES supervisor liveness shield for the FMS.
/// Implements <see cref="IShield"/> matching the agreed <c>UltraDES.MaxPlus.Shielding</c> API.
/// </summary>
public sealed class FmsMaxPlusShield : IShield
{
    private readonly FlexibleManufacturingSystem _fms;
    private readonly Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> _transitions;
    private readonly FmsSustainableRateCertificate _certificate;
    private readonly double _tightnessRatio;

    // Tracks per-resource dispatch counts across the episode so pipelined batches map to the right envelope step.
    private readonly int[] _resourceDispatchCounts = new int[FmsSustainableRateCertificate.ResourceCount];
    private int _completedA;
    private int _completedB;

    // Operations per legacy batch on each resource (C1, C2, Lathe, Mill, Robot, AM, C3, PD).
    private static readonly int[] ResourceOpsPerBatch = [2, 2, 2, 2, 8, 4, 2, 1];

    /// <summary>Creates an event-level FMS sustainable-rate shield.</summary>
    /// <param name="fms">The FMS scheduling problem (provides supervisor transitions and nominal durations).</param>
    /// <param name="certificate">Synthesized max-plus sustainable-rate certificate.</param>
    /// <param name="tightnessRatio">
    /// Optional multiplier on the test envelope slack (default 1.0 uses the certificate's TestSlack directly).
    /// </param>
    public FmsMaxPlusShield(
        FlexibleManufacturingSystem fms,
        FmsSustainableRateCertificate certificate,
        double tightnessRatio = 1.0)
    {
        _fms = fms ?? throw new ArgumentNullException(nameof(fms));
        _certificate = certificate ?? throw new ArgumentNullException(nameof(certificate));
        _transitions = fms.Transitions;
        _tightnessRatio = tightnessRatio;
    }

    /// <summary>The underlying sustainable-rate certificate.</summary>
    public FmsSustainableRateCertificate Certificate => _certificate;

    /// <summary>Resets internal per-episode dispatch counters (call before starting a new episode).</summary>
    public void ResetEpisode()
    {
        Array.Clear(_resourceDispatchCounts);
        _completedA = 0;
        _completedB = 0;
    }

    /// <summary>Creates the initial <see cref="ShieldState"/> from the FMS initial supervisor state.</summary>
    public ShieldState CreateInitialState() =>
        new(_fms.InitialState, new double[FmsSustainableRateCertificate.ResourceCount], new int[8], 0, 0.0);

    /// <summary>
    /// Reconstructs per-resource earliest free dates from a PlanningDES <see cref="Scheduler"/>
    /// (ElapsedTime + remaining clock for active operations, or ElapsedTime if idle).
    /// </summary>
    public static double[] ExtractResourceDates(Scheduler scheduler)
    {
        var dates = new double[FmsSustainableRateCertificate.ResourceCount];
        double now = scheduler.ElapsedTime;
        for (int i = 0; i < dates.Length; i++) dates[i] = now;

        foreach (var (ev, rem) in scheduler.ActiveClocks)
        {
            if (ev.IsControllable || !float.IsFinite(rem)) continue;
            if (int.TryParse(ev.ToString(), out int num) && FmsMaxPlusModel.EndEventResource.TryGetValue(num, out int res))
            {
                double freeAt = now + rem;
                if (freeAt > dates[res]) dates[res] = freeAt;
            }
        }
        return dates;
    }

    /// <inheritdoc/>
    public ShieldDecision Evaluate(ShieldState state, AbstractEvent candidateEvent) =>
        EvaluateInternal(state, candidateEvent, includeFallback: true);

    /// <inheritdoc/>
    public ShieldDecision Monitor(ShieldState state, AbstractEvent proposedEvent) =>
        EvaluateInternal(state, proposedEvent, includeFallback: false);

    /// <inheritdoc/>
    public IReadOnlyList<(AbstractEvent Event, ShieldDecision Decision)> Mask(
        ShieldState state,
        IReadOnlyList<AbstractEvent> enabledEvents)
    {
        var list = new (AbstractEvent, ShieldDecision)[enabledEvents.Count];
        for (int i = 0; i < enabledEvents.Count; i++)
            list[i] = (enabledEvents[i], Evaluate(state, enabledEvents[i]));
        return list;
    }

    /// <inheritdoc/>
    public ShieldState Advance(
        ShieldState state,
        AbstractEvent executedEvent,
        double[]? realizedResourceDates = null,
        int[]? realizedBufferOccupancies = null,
        AbstractState? nextLogicalState = null,
        double? nextCurrentTime = null,
        int? completedBatches = null)
    {
        var nextState = nextLogicalState
            ?? (_transitions.TryGetValue(state.LogicalState, out var map) && map.TryGetValue(executedEvent, out var s2)
                ? s2
                : state.LogicalState);

        double now = nextCurrentTime ?? state.CurrentTime;
        var dates = realizedResourceDates is not null
            ? (double[])realizedResourceDates.Clone()
            : (double[])state.ResourceDates.Clone();

        var buffers = realizedBufferOccupancies is not null
            ? (int[])realizedBufferOccupancies.Clone()
            : (int[])state.BufferOccupancies.Clone();

        if (int.TryParse(executedEvent.ToString(), out int num))
        {
            if (executedEvent.IsControllable && FmsMaxPlusModel.StartEventInfo.TryGetValue(num, out var info))
            {
                _resourceDispatchCounts[info.Resource]++;
                if (realizedResourceDates is null)
                {
                    double start = Math.Max(now, dates[info.Resource]);
                    dates[info.Resource] = start + info.Duration * _certificate.DurationScale;
                }
            }
            else if (!executedEvent.IsControllable)
            {
                if (num == 64) _completedA++;
                else if (num == 66) _completedB++;
            }
            UpdateBufferOccupancies(buffers, num);
        }

        int batches = completedBatches ?? Math.Min(_completedA, _completedB);
        return new ShieldState(nextState, dates, buffers, batches, now);
    }

    /// <summary>
    /// Computes the realized envelope excess max_m (x_m - bound_m) in units of T_c at the current state
    /// (for monitoring realized stochastic trajectories against the certified envelope).
    /// </summary>
    public double ComputeRealizedEnvelopeExcessInPeriods(ShieldState state)
    {
        double tc = _certificate.CertifiedPeriod;
        double maxExcess = double.NegativeInfinity;
        for (int m = 0; m < FmsSustainableRateCertificate.ResourceCount; m++)
        {
            int nEff = EffectiveBatchIndex(state.CompletedBatches, m);
            double bound = EnvelopeBoundForResource(m, nEff, useClaimSlack: true);
            double ex = (state.ResourceDates[m] - bound) / tc;
            if (ex > maxExcess) maxExcess = ex;
        }
        return maxExcess;
    }

    private ShieldDecision EvaluateInternal(ShieldState state, AbstractEvent candidateEvent, bool includeFallback)
    {
        double rate = _certificate.GuaranteedRate;
        double tc = _certificate.CertifiedPeriod;

        // Uncontrollable completions cannot be denied; they enter via Advance/Monitor.
        if (!candidateEvent.IsControllable)
        {
            double realizedEx = ComputeRealizedEnvelopeExcessInPeriods(state) * tc;
            return new ShieldDecision(true, ShieldVerdict.Allowed, rate, tc, realizedEx, null,
                _certificate.Probabilistic, _certificate.ConfidenceLevel);
        }

        // 1. Supervisor logical enablement check
        if (!_transitions.TryGetValue(state.LogicalState, out var enabledMap)
            || !enabledMap.TryGetValue(candidateEvent, out var nextState))
        {
            return new ShieldDecision(false, ShieldVerdict.DeniedDisabled, rate, tc, double.PositiveInfinity,
                includeFallback ? FindFallbackEvent(state, candidateEvent) : null,
                _certificate.Probabilistic, _certificate.ConfidenceLevel);
        }

        // 2. Supervisor liveness / nonblocking check
        if (!nextState.IsMarked && (!_transitions.TryGetValue(nextState, out var nextMap) || nextMap.Count == 0))
        {
            return new ShieldDecision(false, ShieldVerdict.DeniedBlocking, rate, tc, double.PositiveInfinity,
                includeFallback ? FindFallbackEvent(state, candidateEvent) : null,
                _certificate.Probabilistic, _certificate.ConfidenceLevel);
        }

        // 3. Max-plus sustainable-rate envelope projection
        double excess = ProjectEnvelopeExcess(state, candidateEvent);
        if (excess > 1e-6)
        {
            return new ShieldDecision(false, ShieldVerdict.DeniedEnvelope, rate, tc, excess,
                includeFallback ? FindFallbackEvent(state, candidateEvent) : null,
                _certificate.Probabilistic, _certificate.ConfidenceLevel);
        }

        return new ShieldDecision(true, ShieldVerdict.Allowed, rate, tc, excess, null,
            _certificate.Probabilistic, _certificate.ConfidenceLevel);
    }

    private double ProjectEnvelopeExcess(ShieldState state, AbstractEvent candidateEvent)
    {
        if (!int.TryParse(candidateEvent.ToString(), out int num)
            || !FmsMaxPlusModel.StartEventInfo.TryGetValue(num, out var info))
            return 0.0;

        int m = info.Resource;
        double start = Math.Max(state.CurrentTime, state.ResourceDates[m]);
        double projEnd = start + info.Duration * _certificate.DurationScale;

        int nEff = EffectiveBatchIndex(state.CompletedBatches, m);
        double bound = EnvelopeBoundForResource(m, nEff, useClaimSlack: false);
        double excess = projEnd - bound;

        // Propagate along fixed-sequence linear subchains (e.g., C3->PD->C3 paint loop)
        if (FmsMaxPlusModel.FixedChainDownstreamNominal.TryGetValue(num, out double tailNom))
        {
            double chainEnd = projEnd + tailNom * _certificate.DurationScale;
            double c3Bound = EnvelopeBoundForResource(6, EffectiveBatchIndex(state.CompletedBatches, 6), useClaimSlack: false);
            double chainExcess = chainEnd - c3Bound;
            if (chainExcess > excess) excess = chainExcess;
        }

        return excess;
    }

    private int EffectiveBatchIndex(int completedBatches, int resource)
    {
        int opsDone = _resourceDispatchCounts[resource];
        int perBatch = ResourceOpsPerBatch[resource];
        int byResource = opsDone / perBatch;
        return Math.Max(completedBatches, byResource);
    }

    private double EnvelopeBoundForResource(int resource, int batchIdx, bool useClaimSlack)
    {
        double tc = _certificate.CertifiedPeriod;
        double vRes = _certificate.SubEigenvector[FmsSustainableRateCertificate.ProductStreamCount + resource];
        double slack = useClaimSlack ? _certificate.ClaimSlack : _certificate.TestSlack * _tightnessRatio;
        return (batchIdx + 1) * tc + vRes + _certificate.EnvelopeOffset + slack * tc;
    }

    private AbstractEvent? FindFallbackEvent(ShieldState state, AbstractEvent rejected)
    {
        if (!_transitions.TryGetValue(state.LogicalState, out var enabledMap)) return null;
        AbstractEvent? best = null;
        double bestExcess = double.PositiveInfinity;
        foreach (var (ev, next) in enabledMap)
        {
            if (!ev.IsControllable || Equals(ev, rejected)) continue;
            if (!next.IsMarked && (!_transitions.TryGetValue(next, out var nm) || nm.Count == 0)) continue;
            double ex = ProjectEnvelopeExcess(state, ev);
            if (ex < bestExcess)
            {
                bestExcess = ex;
                best = ev;
            }
        }
        return best;
    }

    private static void UpdateBufferOccupancies(int[] b, int evNum)
    {
        // B1..B8 occupancy updates (index 0..7)
        switch (evNum)
        {
            case 12: b[0] = 1; break; case 31: b[0] = 0; break;
            case 22: b[1] = 1; break; case 33: b[1] = 0; break;
            case 32: b[2] = 1; break; case 41: b[2] = 0; break;
            case 42: b[2] = 2; break; case 35: b[2] = 0; break;
            case 34: b[3] = 1; break; case 51: case 53: b[3] = 0; break;
            case 52: b[3] = 2; break; case 37: b[3] = 0; break;
            case 54: b[3] = 3; break; case 39: b[3] = 0; break;
            case 36: b[4] = 1; break; case 61: b[4] = 0; break;
            case 38: b[5] = 1; break; case 63: b[5] = 0; break;
            case 30: b[6] = 1; break; case 71: b[6] = 0; break;
            case 74: b[6] = 2; break; case 65: b[6] = 0; break;
            case 72: b[7] = 1; break; case 81: b[7] = 0; break;
            case 82: b[7] = 2; break; case 73: b[7] = 0; break;
        }
    }
}
