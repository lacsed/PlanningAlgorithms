using System.Collections.Generic;
using UltraDES;

namespace PlanningAlgorithms.Shield;

/// <summary>Verdict returned by a sustainable-rate shield query.</summary>
public enum ShieldVerdict
{
    /// <summary>Candidate event is allowed by both supervisor liveness and the max-plus envelope.</summary>
    Allowed,

    /// <summary>Candidate event is not covered by the certified mode set.</summary>
    DeniedNotCertified,

    /// <summary>Candidate event would violate the certified max-plus sustainable-rate envelope.</summary>
    DeniedEnvelope,

    /// <summary>Candidate event is logically disabled in the current supervisor state.</summary>
    DeniedDisabled,

    /// <summary>Candidate event would lead to a blocking or dead-end state.</summary>
    DeniedBlocking,

    /// <summary>Candidate event would leave no way to make progress.</summary>
    DeniedNoProgress,

    /// <summary>Certified continuation admitted while outside the envelope (nominal rate guarantee suspended until re-entry).</summary>
    AllowedOutsideEnvelope
}

/// <summary>
/// Decision returned by <see cref="IShield.Evaluate"/> for a candidate event at a given state.
/// Matches the additive <c>UltraDES.MaxPlus.Shielding.ShieldDecision</c> contract.
/// </summary>
public readonly record struct ShieldDecision(
    bool Allowed,
    ShieldVerdict Verdict,
    double GuaranteedRate,
    double CertifiedPeriod,
    double EnvelopeExcess,
    AbstractEvent? FallbackEvent,
    bool Probabilistic,
    double ConfidenceLevel);

/// <summary>
/// Runtime state passed to the event-level sustainable-rate shield:
/// supervisor state, per-resource availability dates, buffer occupancies, completed batches, and current time.
/// </summary>
public sealed record ShieldState(
    AbstractState LogicalState,
    double[] ResourceDates,
    int[] BufferOccupancies,
    int CompletedBatches,
    double CurrentTime,
    bool HasActiveUncontrollableTasks = false);

/// <summary>
/// Adapter interface matching the agreed <c>UltraDES.MaxPlus.Shielding.SustainableRateShield</c> API
/// so the empirical prototype can be swapped seamlessly with the formal UltraDES.MaxPlus implementation.
/// </summary>
public interface IShield
{
    /// <summary>Evaluates whether <paramref name="candidateEvent"/> is allowed from <paramref name="state"/>.</summary>
    ShieldDecision Evaluate(ShieldState state, AbstractEvent candidateEvent);

    /// <summary>Evaluates all <paramref name="enabledEvents"/> from <paramref name="state"/>.</summary>
    IReadOnlyList<(AbstractEvent Event, ShieldDecision Decision)> Mask(
        ShieldState state,
        IReadOnlyList<AbstractEvent> enabledEvents);

    /// <summary>
    /// Advances the shield state after <paramref name="executedEvent"/> (controllable or uncontrollable).
    /// Uncontrollable completions update the realized contour only through <see cref="Advance"/> and <see cref="Monitor"/>.
    /// </summary>
    ShieldState Advance(
        ShieldState state,
        AbstractEvent executedEvent,
        double[]? realizedResourceDates = null,
        int[]? realizedBufferOccupancies = null,
        AbstractState? nextLogicalState = null,
        double? nextCurrentTime = null,
        int? completedBatches = null);

    /// <summary>Monitors a proposed event against the certificate without modifying controller decisions.</summary>
    ShieldDecision Monitor(ShieldState state, AbstractEvent proposedEvent);

    /// <summary>
    /// When every ranked controllable proposal was denied and no uncontrollable completion is active,
    /// asks the shield for a certified continuation (rank-descending progress step). Returns false when
    /// the shield does not support certified continuation or no continuation exists.
    /// </summary>
    bool TryCertifiedContinuation(
        ShieldState state,
        IReadOnlyList<AbstractEvent> rankedControllableEvents,
        out AbstractEvent? continuation,
        out bool outsideEnvelope)
    {
        continuation = null;
        outsideEnvelope = false;
        return false;
    }
}

/// <summary>Per-episode telemetry collected when running a policy with an <see cref="IShield"/>.</summary>
/// <summary>Explicit contract when the shield denies all feasible controllable actions and no uncontrollable task is active.</summary>
public enum ShieldEmptyMaskPolicy
{
    /// <summary>Strict zero-bypass contract: abort the episode cleanly without executing any denied action.</summary>
    StrictAbort = 0,

    /// <summary>Explicit fail-open contract: execute the top-ranked controllable action and log a ForcedBypass + shield-override violation.</summary>
    FailOpenWithOverride = 1,

    /// <summary>Strict zero-bypass contract that, instead of aborting, executes the shield's certified continuation (T3b) and counts it when outside the envelope.</summary>
    CertifiedContinuation = 2
}

public sealed class ShieldRunMetrics
{
    /// <summary>Number of controllable dispatch decision points evaluated.</summary>
    public int TotalDecisions { get; set; }

    /// <summary>Number of decision points where the shield rejected the policy's top controllable action.</summary>
    public int Interventions { get; set; }

    /// <summary>Number of candidate evaluations rejected for supervisor liveness / blocking.</summary>
    public int LivenessRejections { get; set; }

    /// <summary>Number of candidate evaluations rejected with <see cref="ShieldVerdict.DeniedNoProgress"/>.</summary>
    public int NoProgressRejections { get; set; }

    /// <summary>Number of candidate evaluations rejected for violating the max-plus rate envelope.</summary>
    public int RateEnvelopeRejections { get; set; }

    /// <summary>Number of decisions where all controllable proposals were denied and the plant waited for an active uncontrollable completion.</summary>
    public int WaitFallbacks { get; set; }

    /// <summary>Number of decisions where all controllable proposals were denied with no active uncontrollable task, forcing a liveness bypass.</summary>
    public int ForcedBypasses { get; set; }

    /// <summary>Number of episodes aborted under <see cref="ShieldEmptyMaskPolicy.StrictAbort"/> when the shield denied all feasible actions with no active uncontrollable task.</summary>
    public int StrictShieldAborts { get; set; }

    /// <summary>Explicit count of fail-open override violations (each ForcedBypass is counted as a violated shield decision).</summary>
    public int ShieldOverrideViolations { get; set; }

    /// <summary>Number of executed controllable decisions admitted outside the envelope (ranked recovery with positive excess, or certified continuation outside the envelope).</summary>
    public int OutsideEnvelopeDecisions { get; set; }

    /// <summary>Number of executed certified continuations selected when the ranked mask was empty and no uncontrollable completion was active.</summary>
    public int CertifiedContinuations { get; set; }

    /// <summary>Number of controllable decisions executed by the shield (denominator of the outside-envelope decision rate).</summary>
    public int ExecutedControllableDecisions { get; set; }

    /// <summary>Number of realized checkpoints where the actual state exceeded the certified envelope.</summary>
    public int EnvelopeViolations { get; set; }

    /// <summary>Number of realized checkpoints inspected.</summary>
    public int Checkpoints { get; set; }

    /// <summary>Largest observed envelope excess (in units of the certified period T_c; 0 if never exceeded).</summary>
    public double MaxEnvelopeExcessInPeriods { get; set; }

    /// <summary>Total wall-clock time spent inside shield evaluations (ms).</summary>
    public double TotalDecisionMilliseconds { get; set; }

    /// <summary>Fraction of controllable decisions where the shield intervened.</summary>
    public double InterventionRate => TotalDecisions > 0 ? (double)Interventions / TotalDecisions : 0.0;

    /// <summary>Fraction of realized checkpoints where the state exceeded the certified envelope.</summary>
    public double ViolationRate => Checkpoints > 0 ? (double)EnvelopeViolations / Checkpoints : 0.0;
}
