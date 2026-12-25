#if HAS_ULTRADES_MAXPLUS
using System;
using System.Collections.Generic;
using System.Linq;
using PlanningAlgorithms.Mdp;
using PlanningDES;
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
/// (16-slot coupled resource+buffer heap model, transient offset W, and excess-non-increasing recovery)
/// behind PlanningAlgorithms' <see cref="IShield"/> interface.
/// </summary>
public sealed class UltraDesMaxPlusShieldAdapter : IShield
{
    private readonly FormalShield _inner;
    private readonly Dictionary<string, int> _slotIndex;
    private readonly double[] _slotDates;
    private FormalState _formalState;

    /// <summary>Creates an adapter around a formal <see cref="FormalShield"/>.</summary>
    public UltraDesMaxPlusShieldAdapter(FormalShield inner, AbstractState initialLogicalState)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _slotIndex = inner.Model.Slots.Select((s, i) => (s, i)).ToDictionary(p => p.s, p => p.i, StringComparer.Ordinal);
        _slotDates = new double[inner.Model.Slots.Count];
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

    /// <summary>Number of excess-non-increasing recoveries admitted while outside the envelope.</summary>
    public int RecoveryCount { get; private set; }

    /// <inheritdoc/>
    public ShieldDecision Evaluate(ShieldState state, AbstractEvent candidateEvent)
    {
        if (!candidateEvent.IsControllable)
            return new ShieldDecision(true, ShieldVerdict.Allowed, _inner.Certificate.GuaranteedRate,
                _inner.Certificate.CertifiedPeriod, 0.0, null,
                _inner.Certificate.HorizonOperations.HasValue, _inner.Certificate.ConfidenceLevel);

        var d = _inner.Evaluate(ToFormal(state), candidateEvent);
        if (d.Allowed && d.EnvelopeExcess > _inner.Options.Tolerance && state.HasActiveUncontrollableTasks)
            RecoveryCount++;
        return Map(d);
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
        double now = nextCurrentTime ?? state.CurrentTime;
        if (_inner.Model.Pieces.TryGetValue(executedEvent, out var piece))
        {
            foreach (var slot in piece.Upper.Keys)
                if (_slotIndex.TryGetValue(slot, out int idx))
                    _slotDates[idx] = now;
        }
        var realized = MaxPlusVector.FromValues(_slotDates);

        var advanced = _inner.Advance(ToFormal(state), executedEvent, realized, now, state.HasActiveUncontrollableTasks);
        _formalState = advanced with
        {
            LogicalState = nextLogicalState ?? advanced.LogicalState,
            Contour = realized,
            CompletedBatches = completedBatches ?? advanced.CompletedBatches,
            EventsInCurrentBatch = completedBatches.HasValue ? 0 : advanced.EventsInCurrentBatch,
            ExecutedEventCount = advanced.ExecutedEventCount,
            CurrentTime = now,
            HasActiveUncontrollableTasks = state.HasActiveUncontrollableTasks
        };

        var resDates = realizedResourceDates is not null
            ? (double[])realizedResourceDates.Clone()
            : _slotDates.Take(Math.Min(8, _slotDates.Length)).ToArray();

        return new ShieldState(
            _formalState.LogicalState,
            resDates,
            realizedBufferOccupancies is not null ? (int[])realizedBufferOccupancies.Clone() : (int[])state.BufferOccupancies.Clone(),
            _formalState.CompletedBatches,
            now,
            _formalState.HasActiveUncontrollableTasks);
    }


    /// <summary>Whether this adapter was built with certified continuation (T3b) enabled.</summary>
    public bool CertifiedContinuationEnabled => _inner.Options.AllowCertifiedContinuation && _inner.Options.CertifiedSubAutomaton is not null;

    /// <summary>Number of certified continuations admitted outside the envelope by the formal shield.</summary>
    public int OutsideEnvelopeContinuationCount => _inner.MonitorStats.OutsideEnvelopeContinuationCount;

    /// <inheritdoc/>
    public bool TryCertifiedContinuation(
        ShieldState state,
        IReadOnlyList<AbstractEvent> rankedControllableEvents,
        out AbstractEvent? continuation,
        out bool outsideEnvelope)
    {
        continuation = null;
        outsideEnvelope = false;
        if (!CertifiedContinuationEnabled) return false;
        var ranked = rankedControllableEvents.Where(e => e.IsControllable).ToArray();
        var mask = _inner.Mask(ToFormal(state), ranked, allowWait: true);
        if (mask.SelectedEvent is null || mask.ShouldWait) return false;
        continuation = mask.SelectedEvent;
        outsideEnvelope = mask.IsOutsideEnvelope
            || mask.SelectedDecision is { } sd && (sd.Verdict == FormalVerdict.AllowedOutsideEnvelope
                || !double.IsFinite(sd.EnvelopeExcess) || sd.EnvelopeExcess > _inner.Options.Tolerance);
        return true;
    }

    /// <inheritdoc/>
    public ShieldDecision Monitor(ShieldState state, AbstractEvent proposedEvent)
    {
        if (proposedEvent.IsControllable)
            return Map(_inner.Monitor(ToFormal(state), proposedEvent));

        int batchIdx = Math.Max(1, _formalState.CompletedBatches + (_formalState.EventsInCurrentBatch > 0 ? 1 : 0));
        var bound = _inner.Certificate.EnvelopeBound(batchIdx, useClaimSlack: true);
        double maxExcess = double.NegativeInfinity;
        for (int i = 0; i < _slotDates.Length; i++)
        {
            double ex = _slotDates[i] - bound[i].Value;
            if (ex > maxExcess) maxExcess = ex;
        }
        bool allowed = maxExcess <= _inner.Options.Tolerance;
        return new ShieldDecision(allowed,
            allowed ? ShieldVerdict.Allowed : ShieldVerdict.DeniedEnvelope,
            _inner.Certificate.GuaranteedRate, _inner.Certificate.CertifiedPeriod, maxExcess, null,
            _inner.Certificate.HorizonOperations.HasValue, _inner.Certificate.ConfidenceLevel);
    }

    private FormalState ToFormal(ShieldState state) => _formalState with
    {
        LogicalState = state.LogicalState,
        Contour = MaxPlusVector.FromValues(_slotDates),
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
            FormalVerdict.AllowedOutsideEnvelope => ShieldVerdict.AllowedOutsideEnvelope,
            _ => ShieldVerdict.DeniedEnvelope
        },
        d.GuaranteedRate, d.CertifiedPeriod, d.EnvelopeExcess, d.FallbackEvent, d.IsProbabilistic, d.ConfidenceLevel);
}

/// <summary>Cached 16-slot coupled FMS heap model, steady-state pipeline morphism (T* = 157 s), and nominal trajectory.</summary>
public sealed record CoupledFmsReference(
    HeapModel CoupledModel,
    MaxPlusMatrix PipelineMorphism,
    AbstractEvent[] SteadyStateCycle,
    AbstractEvent[] BatchStarts,
    IReadOnlyList<(MaxPlusVector Contour, int CompletedBatches, int PrefixLength)> NominalTrajectory,
    double NominalKarpPeriod);

/// <summary>Factory building coupled 16-slot <c>UltraDES.MaxPlus.Shielding</c> FMS models and calibrated certificates.</summary>
public static class FmsFormalShieldFactory
{
    private static readonly int[] ProductAEvents = [11, 12, 31, 32, 41, 42, 35, 36, 61, 21, 22, 33, 34, 51, 52, 37, 38, 63, 64];
    private static readonly int[] ProductBEvents = [11, 12, 31, 32, 41, 42, 35, 36, 61, 21, 22, 33, 34, 53, 54, 39, 30, 71, 72, 81, 82, 73, 74, 65, 66];

    /// <summary>Builds the legacy 8-slot diagonal heap-of-pieces model (kept for comparison).</summary>
    public static (HeapModel Model, AbstractEvent[] NominalBatch, AbstractEvent[] BatchStarts) BuildFmsHeap(
        FlexibleManufacturingSystem fms)
    {
        var e = fms._e;
        var pieces = BuildSingleSlotPieces(e);
        var model = new HeapModel(["C1", "C2", "Lathe", "Mill", "Robot", "AM", "C3", "PD"], pieces);
        var nominalBatch = ProductAEvents.Concat(ProductBEvents).Select(n => e[n]).ToArray();
        return (model, nominalBatch, [e[11], e[21]]);
    }

    /// <summary>
    /// Builds the 16-slot coupled FMS heap model (8 resources + 8 buffers B1..B8) with non-diagonal
    /// morphisms, extracts the repeating steady-state pipeline cycle (Karp T* = 157 s/batch), and
    /// records the nominal b=4 trajectory for <c>WithTransientOffset</c> calibration.
    /// </summary>
    public static CoupledFmsReference BuildCoupledFmsReference(FlexibleManufacturingSystem fms, SctMdpModel? prebuiltModel = null)
    {
        var e = fms._e;
        var singlePieces = BuildSingleSlotPieces(e);
        var buffers = fms.Specifications;
        var coupledPieces = new Dictionary<AbstractEvent, HeapPiece>();

        foreach (var (number, ev) in e)
        {
            var (machine, duration) = singlePieces[ev].Upper.Single();
            var slots = buffers.Where(b => b.Events.Contains(ev)).Select(b => b.Name).Prepend(machine).ToArray();
            if (number is 63 or 65)
            {
                coupledPieces[ev] = new HeapPiece(
                    slots.ToDictionary(s => s, s => s == machine ? 0.0 : duration),
                    slots.ToDictionary(s => s, _ => duration));
            }
            else
            {
                coupledPieces[ev] = HeapPiece.Task(duration, slots);
            }
        }

        string[] resourceSlots = ["C1", "C2", "Lathe", "Mill", "Robot", "AM", "C3", "PD"];
        var allSlots = resourceSlots.Concat(buffers.Select(b => b.Name)).ToArray();
        var coupledModel = new HeapModel(allSlots, coupledPieces);
        var slotIdx = allSlots.Select((s, i) => (s, i)).ToDictionary(p => p.s, p => p.i, StringComparer.Ordinal);

        // Run nominal Static SMDP on b=4 to obtain the exact steady-state pipelined cycle and reference trajectory
        var mdpModel = prebuiltModel ?? SctMdpModel.FromSystem(new MonolithicLogicalSystem(fms));
        var smdpRun = SemiMdpTimedSequenceGeneration.RunMonolithic(
            fms, 4, new SemiMdpConfig(Gamma: 0.7, Adaptive: false), prebuiltModel: mdpModel);
        var word = smdpRun.Sequence.Sequence;

        // Replay the nominal word through PlanningDES Scheduler to record exact 16-slot handoff timestamps
        var scheduler = fms.InitialScheduler;
        var dates = new double[allSlots.Length];
        var trajectory = new List<(MaxPlusVector, int, int)>(word.Length);
        int completed = 0, prefix = 0;

        foreach (var ev in word)
        {
            scheduler = scheduler.Update(ev);
            double t = scheduler.ElapsedTime;
            foreach (var slot in coupledPieces[ev].Upper.Keys)
                dates[slotIdx[slot]] = t;

            // Match SustainableRateShield.NextBatch exactly: 44 events per FMS batch
            prefix++;
            if (prefix >= 44)
            {
                completed++;
                prefix = 0;
            }
            trajectory.Add((MaxPlusVector.FromValues(dates), completed, prefix));
        }

        int start = Array.IndexOf(word, e[66]) + 1;
        var cycle = word.Skip(start).Take(44).ToArray();
        var pipelineMorphism = coupledModel.WordMorphism(cycle);
        double karpPeriod = Spectral.KarpEigenvalue(pipelineMorphism).Value;

        return new CoupledFmsReference(
            coupledModel,
            pipelineMorphism,
            cycle,
            [e[11], e[21]],
            trajectory,
            karpPeriod);
    }

    /// <summary>Builds a coupled nominal certificate with T_c = 157 * (1 + epsilon) calibrated by WithTransientOffset.</summary>
    public static SustainableRateCertificate BuildCoupledNominalCertificate(
        CoupledFmsReference reference,
        double relativeEpsilon = 0.0,
        double testSlack = 0.0,
        double claimSlack = 0.0)
    {
        var raw = SustainableRateCertificate.BuildFromModes(
            [new SwitchingMode("pipeline", reference.PipelineMorphism)],
            new SustainableRateCertificateOptions(
                PeriodSlack: reference.NominalKarpPeriod * relativeEpsilon,
                TestSlack: testSlack,
                ClaimSlack: claimSlack));
        return raw.WithTransientOffset(reference.NominalTrajectory);
    }

    /// <summary>Builds a coupled formal Sidak probabilistic certificate (full horizon or T5c near-critical horizon).</summary>
    public static SustainableRateCertificate BuildCoupledSidakCertificate(
        CoupledFmsReference reference,
        int batches,
        double confidence,
        int? horizonOpsOverride = null,
        double testSlack = 0.0,
        double claimSlack = 0.0)
    {
        var raw = SustainableRateCertificate.BuildFromModes(
            [new SwitchingMode("pipeline", reference.PipelineMorphism)],
            new SustainableRateCertificateOptions(TestSlack: testSlack, ClaimSlack: claimSlack),
            probabilistic: new ProbabilisticCertificateOptions(
                ConfidenceLevel: confidence,
                HorizonOperations: horizonOpsOverride ?? batches * 17,
                Uncertainty: TruncatedNormalUncertainty.Mc30Default,
                UseSidak: true));
        return raw.WithTransientOffset(reference.NominalTrajectory);
    }

    /// <summary>Creates a fresh <see cref="UltraDesMaxPlusShieldAdapter"/> with AllowExcessNonIncreasingRecovery enabled.</summary>
    public static UltraDesMaxPlusShieldAdapter CreateCoupledAdapter(
        FlexibleManufacturingSystem fms,
        CoupledFmsReference reference,
        SustainableRateCertificate certificate,
        int targetBatches,
        bool allowRecovery = true,
        bool certifiedContinuation = false)
    {
        certifiedContinuation = certifiedContinuation || EnableCertifiedContinuationByDefault;
        var options = new EventShieldOptions(
            BatchStartEvents: reference.BatchStarts,
            BatchSizeInEvents: 44,
            TargetBatches: targetBatches,
            AllowExcessNonIncreasingRecovery: allowRecovery);
        if (certifiedContinuation)
        {
            options = options with
            {
                AllowCertifiedContinuation = true,
                CertifiedSubAutomaton = MonolithicCertifiedGraph(fms)
            };
        }
        var inner = new FormalShield(
            certificate,
            fms.Supervisor,
            reference.CoupledModel,
            options,
            certifiedContinuationOrder: reference.SteadyStateCycle);
        return new UltraDesMaxPlusShieldAdapter(inner, fms.InitialState);
    }


    /// <summary>When true, coupled adapters enable T3b certified continuation unless the caller opts in explicitly.</summary>
    public static bool EnableCertifiedContinuationByDefault;

    private static CertifiedSubAutomaton? _monolithicGraph;
    private static UltraDES.DeterministicFiniteAutomaton? _monolithicGraphSupervisor;
    private static readonly object GraphLock = new();

    /// <summary>Certified graph of the monolithic FMS supervisor (every supervised edge retained), built once per supervisor instance.</summary>
    public static CertifiedSubAutomaton MonolithicCertifiedGraph(FlexibleManufacturingSystem fms)
    {
        lock (GraphLock)
        {
            if (_monolithicGraph is null || !ReferenceEquals(_monolithicGraphSupervisor, fms.Supervisor))
            {
                _monolithicGraph = CertifiedSubAutomaton.FromMonolithicSupervisor(fms.Supervisor, (_, _, _) => true);
                _monolithicGraphSupervisor = fms.Supervisor;
            }
            return _monolithicGraph;
        }
    }

    private static Dictionary<AbstractEvent, HeapPiece> BuildSingleSlotPieces(IReadOnlyDictionary<int, AbstractEvent> e) => new()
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
}
#endif
