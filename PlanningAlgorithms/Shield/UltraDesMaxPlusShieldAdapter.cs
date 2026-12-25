#if HAS_ULTRADES_MAXPLUS
using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES.Problems;
using UltraDES;
using UltraDES.MaxPlus;
using UltraDES.MaxPlus.Shielding;
using FormalShield = UltraDES.MaxPlus.Shielding.SustainableRateShield;
using FormalDecision = UltraDES.MaxPlus.Shielding.ShieldDecision;
using FormalState = UltraDES.MaxPlus.Shielding.ShieldState;
using FormalVerdict = UltraDES.MaxPlus.Shielding.ShieldVerdict;

namespace PlanningAlgorithms.Shield;

/// <summary>
/// Thin adapter wrapping <c>UltraDES.MaxPlus.Shielding.SustainableRateShield</c>
/// behind PlanningAlgorithms' <see cref="IShield"/> interface.
/// </summary>
public sealed class UltraDesMaxPlusShieldAdapter : IShield
{
    private readonly FormalShield _inner;
    private FormalState _formalState;

    /// <summary>Creates an adapter around a formal <see cref="FormalShield"/>.</summary>
    public UltraDesMaxPlusShieldAdapter(FormalShield inner, AbstractState initialLogicalState)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _formalState = new FormalState(
            initialLogicalState,
            MaxPlusVector.Unit(inner.Model.Slots.Count),
            CompletedBatches: 0,
            CurrentTime: 0.0);
    }

    /// <summary>Underlying formal sustainable-rate certificate.</summary>
    public SustainableRateCertificate Certificate => _inner.Certificate;

    /// <summary>Diagnostic monitor snapshot from the underlying formal shield.</summary>
    public ShieldMonitorSnapshot MonitorStats => _inner.MonitorStats;

    /// <inheritdoc/>
    public ShieldDecision Evaluate(ShieldState state, AbstractEvent candidateEvent)
    {
        if (!candidateEvent.IsControllable)
            return new ShieldDecision(true, ShieldVerdict.Allowed, _inner.Certificate.GuaranteedRate,
                _inner.Certificate.CertifiedPeriod, 0.0, null,
                _inner.Certificate.HorizonOperations.HasValue, _inner.Certificate.ConfidenceLevel);

        return Map(_inner.Evaluate(ToFormal(state), candidateEvent));
    }

    /// <inheritdoc/>
    public IReadOnlyList<(AbstractEvent Event, ShieldDecision Decision)> Mask(
        ShieldState state, IReadOnlyList<AbstractEvent> enabledEvents)
    {
        var controllable = enabledEvents.Where(e => e.IsControllable).ToArray();
        var masked = _inner.Mask(ToFormal(state), controllable);
        return masked.Decisions.Select(d => (d.Event, Map(d.Decision))).ToArray();
    }

    /// <inheritdoc/>
    public ShieldState Advance(
        ShieldState state, AbstractEvent executedEvent, double[]? realizedResourceDates = null,
        int[]? realizedBufferOccupancies = null, AbstractState? nextLogicalState = null,
        double? nextCurrentTime = null, int? completedBatches = null)
    {
        var realized = realizedResourceDates is not null ? MaxPlusVector.FromValues(realizedResourceDates) : null;
        _formalState = _inner.Advance(ToFormal(state), executedEvent, realized, nextCurrentTime, state.HasActiveUncontrollableTasks);
        return new ShieldState(
            nextLogicalState ?? _formalState.LogicalState,
            realizedResourceDates is not null ? (double[])realizedResourceDates.Clone() : Enumerable.Range(0, _formalState.Contour.Length).Select(i => _formalState.Contour[i].Value).ToArray(),
            realizedBufferOccupancies is not null ? (int[])realizedBufferOccupancies.Clone() : (int[])state.BufferOccupancies.Clone(),
            completedBatches ?? _formalState.CompletedBatches,
            nextCurrentTime ?? _formalState.CurrentTime,
            _formalState.HasActiveUncontrollableTasks);
    }

    /// <inheritdoc/>
    public ShieldDecision Monitor(ShieldState state, AbstractEvent proposedEvent)
    {
        var contour = MaxPlusVector.FromValues(state.ResourceDates);
        var before = _formalState with { CurrentTime = state.CurrentTime, HasActiveUncontrollableTasks = state.HasActiveUncontrollableTasks };
        if (proposedEvent.IsControllable)
            return Map(_inner.Monitor(before, proposedEvent));
        // Monitor realized contour on uncontrollable completion against the formal claimed envelope.
        double boundExcess = double.NegativeInfinity;
        var bound = _inner.Certificate.EnvelopeBound(Math.Max(1, _formalState.CompletedBatches + (_formalState.EventsInCurrentBatch > 0 ? 1 : 0)), useClaimSlack: true);
        for (int i = 0; i < contour.Length; i++)
        {
            double ex = contour[i].Value - bound[i].Value;
            if (ex > boundExcess) boundExcess = ex;
        }
        return new ShieldDecision(boundExcess <= _inner.Options.Tolerance,
            boundExcess <= _inner.Options.Tolerance ? ShieldVerdict.Allowed : ShieldVerdict.DeniedEnvelope,
            _inner.Certificate.GuaranteedRate, _inner.Certificate.CertifiedPeriod, boundExcess, null,
            _inner.Certificate.HorizonOperations.HasValue, _inner.Certificate.ConfidenceLevel);
    }

    private FormalState ToFormal(ShieldState state) => _formalState with
    {
        LogicalState = state.LogicalState,
        Contour = MaxPlusVector.FromValues(state.ResourceDates),
        CurrentTime = state.CurrentTime,
        HasActiveUncontrollableTasks = state.HasActiveUncontrollableTasks
    };

    private static ShieldDecision Map(FormalDecision d) => new(
        d.Allowed,
        d.Verdict switch
        {
            FormalVerdict.Allowed => ShieldVerdict.Allowed,
            FormalVerdict.DeniedNotCertified => ShieldVerdict.DeniedNotCertified,
            FormalVerdict.DeniedEnvelope => ShieldVerdict.DeniedEnvelope,
            FormalVerdict.DeniedDisabled => ShieldVerdict.DeniedDisabled,
            FormalVerdict.DeniedBlocking => ShieldVerdict.DeniedBlocking,
            FormalVerdict.DeniedNoProgress => ShieldVerdict.DeniedNoProgress,
            _ => ShieldVerdict.DeniedEnvelope
        },
        d.GuaranteedRate, d.CertifiedPeriod, d.EnvelopeExcess, d.FallbackEvent, d.IsProbabilistic, d.ConfidenceLevel);
}

/// <summary>Factory building formal <c>UltraDES.MaxPlus.Shielding</c> FMS heap models and certificates.</summary>
public static class FmsFormalShieldFactory
{
    private static readonly int[] ProductAEvents = [11, 12, 31, 32, 41, 42, 35, 36, 61, 21, 22, 33, 34, 51, 52, 37, 38, 63, 64];
    private static readonly int[] ProductBEvents = [11, 12, 31, 32, 41, 42, 35, 36, 61, 21, 22, 33, 34, 53, 54, 39, 30, 71, 72, 81, 82, 73, 74, 65, 66];

    /// <summary>Builds the 8-slot heap-of-pieces model matching PlanningDES's <see cref="FlexibleManufacturingSystem"/>.</summary>
    public static (HeapModel Model, AbstractEvent[] NominalBatch, AbstractEvent[] BatchStarts) BuildFmsHeap(
        FlexibleManufacturingSystem fms)
    {
        var e = fms._e;
        var pieces = new Dictionary<AbstractEvent, HeapPiece>
        {
            [e[11]] = HeapPiece.Task(0, "C1"), [e[12]] = HeapPiece.Task(25, "C1"),
            [e[21]] = HeapPiece.Task(0, "C2"), [e[22]] = HeapPiece.Task(25, "C2"),
            [e[41]] = HeapPiece.Task(0, "Lathe"), [e[42]] = HeapPiece.Task(30, "Lathe"),
            [e[81]] = HeapPiece.Task(0, "PD"), [e[82]] = HeapPiece.Task(24, "PD"),
            [e[51]] = HeapPiece.Task(0, "Mill"), [e[52]] = HeapPiece.Task(38, "Mill"),
            [e[53]] = HeapPiece.Task(0, "Mill"), [e[54]] = HeapPiece.Task(32, "Mill"),
            [e[71]] = HeapPiece.Task(0, "C3"), [e[72]] = HeapPiece.Task(25, "C3"),
            [e[73]] = HeapPiece.Task(0, "C3"), [e[74]] = HeapPiece.Task(25, "C3"),
            [e[31]] = HeapPiece.Task(0, "Robot"), [e[32]] = HeapPiece.Task(21, "Robot"),
            [e[33]] = HeapPiece.Task(0, "Robot"), [e[34]] = HeapPiece.Task(19, "Robot"),
            [e[35]] = HeapPiece.Task(0, "Robot"), [e[36]] = HeapPiece.Task(16, "Robot"),
            [e[37]] = HeapPiece.Task(0, "Robot"), [e[38]] = HeapPiece.Task(24, "Robot"),
            [e[39]] = HeapPiece.Task(0, "Robot"), [e[30]] = HeapPiece.Task(20, "Robot"),
            [e[61]] = HeapPiece.Task(0, "AM"), [e[63]] = HeapPiece.Task(15, "AM"),
            [e[65]] = HeapPiece.Task(15, "AM"), [e[64]] = HeapPiece.Task(25, "AM"),
            [e[66]] = HeapPiece.Task(25, "AM")
        };

        var model = new HeapModel(["C1", "C2", "Lathe", "Mill", "Robot", "AM", "C3", "PD"], pieces);
        var nominalBatch = ProductAEvents.Concat(ProductBEvents).Select(n => e[n]).ToArray();
        AbstractEvent[] batchStarts = [e[11], e[21]];
        return (model, nominalBatch, batchStarts);
    }

    /// <summary>Builds a nominal formal certificate with base T* = 156 s/batch plus relative slack epsilon.</summary>
    public static SustainableRateCertificate BuildNominalCertificate(HeapModel model, AbstractEvent[] nominalBatch, double relativeEpsilon = 0.0)
    {
        var batchMorphism = model.WordMorphism(nominalBatch);
        return SustainableRateCertificate.BuildFromModes(
            [new SwitchingMode("A+B", batchMorphism)],
            new SustainableRateCertificateOptions(PeriodSlack: 156.0 * relativeEpsilon + 1e-6));
    }

    /// <summary>Builds a formal Šidák probabilistic certificate over the full horizon (44 * batches operations).</summary>
    public static SustainableRateCertificate BuildSidakCertificate(HeapModel model, AbstractEvent[] nominalBatch, int batches, double confidence)
    {
        var batchMorphism = model.WordMorphism(nominalBatch);
        return SustainableRateCertificate.BuildFromModes(
            [new SwitchingMode("A+B", batchMorphism)],
            new SustainableRateCertificateOptions(PeriodSlack: 1e-6),
            probabilistic: new ProbabilisticCertificateOptions(
                ConfidenceLevel: confidence,
                HorizonOperations: batches * nominalBatch.Length,
                Uncertainty: TruncatedNormalUncertainty.Mc30Default,
                UseSidak: true));
    }

    /// <summary>Creates a fresh <see cref="UltraDesMaxPlusShieldAdapter"/> for one FMS episode.</summary>
    public static UltraDesMaxPlusShieldAdapter CreateAdapter(
        FlexibleManufacturingSystem fms,
        HeapModel model,
        AbstractEvent[] nominalBatch,
        AbstractEvent[] batchStarts,
        SustainableRateCertificate certificate,
        int targetBatches)
    {
        var inner = new FormalShield(
            certificate,
            fms.Supervisor,
            model,
            new EventShieldOptions(BatchStartEvents: batchStarts, BatchSizeInEvents: nominalBatch.Length, TargetBatches: targetBatches),
            certifiedContinuationOrder: nominalBatch);
        return new UltraDesMaxPlusShieldAdapter(inner, fms.InitialState);
    }
}
#endif
