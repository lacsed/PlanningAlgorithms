using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Shield;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Configuration for <see cref="AdaptiveTimedSequenceGeneration"/> and <see cref="AdaptiveMdpPlanningAlgorithm"/>.</summary>
public sealed record AdaptiveMdpConfig(
    double Gamma = ModifiedValueIterationSolver.DefaultGamma,
    bool UseModularLagrangian = false,
    AdaptiveWeightConfig? WeightConfig = null,
    double ValueTolerance = 1e-6,
    int LagrangianColdIterations = 250,
    int LagrangianWarmIterations = 60,
    bool UseWarmStart = true,
    double[]? InitialWeights = null);

/// <summary>One online replanning event recorded during adaptive MDP execution.</summary>
public sealed record AdaptiveReplanEvent(
    int ObservationIndex,
    double ElapsedTime,
    double MaxWeightShift,
    int Iterations,
    int LocalSweeps,
    double ReplanMilliseconds);

/// <summary>Measured outcome of an adaptive (or static) timed MDP execution.</summary>
public sealed record AdaptiveMdpRunResult(
    TimedSequence Sequence,
    double Makespan,
    int ReplanCount,
    int ColdStartIterations,
    int ColdStartLocalSweeps,
    double AverageWarmStartIterations,
    double AverageWarmStartLocalSweeps,
    int TotalUncontrollableObservations,
    double SolveMilliseconds,
    double ReplanMilliseconds,
    IReadOnlyDictionary<AbstractEvent, double> FinalWeights,
    IReadOnlyList<AdaptiveReplanEvent> ReplanHistory,
    MviSolution? FinalMonolithicSolution = null,
    LagrangianMdpSolution? FinalLagrangianSolution = null);

/// <summary>
/// Online Adaptive Autoregressive Timed Sequence Generation: starts from prior uncontrollable event weights
/// (uniform by default), observes competing-risks races and elapsed processing times during timed execution,
/// updates weights autoregressively via <see cref="AutoregressiveEventWeightEstimator"/>, and incrementally
/// replans via warm-start in either Monolithic MVI or Modular Lagrangian Relaxation.
/// </summary>
public static class AdaptiveTimedSequenceGeneration
{
    /// <summary>Runs adaptive monolithic MVI + TSG with online autoregressive weight updates and warm-start replanning.</summary>
    public static AdaptiveMdpRunResult RunMonolithic(
        ISchedulingProblem problem,
        int products,
        AdaptiveMdpConfig? config = null,
        IDurationModel? durationModel = null,
        Random? rng = null,
        Func<AbstractEvent, int, float>? dynamicDurationOverride = null,
        AutoregressiveEventWeightEstimator? sharedEstimator = null,
        MviSolution? warmStartSolution = null,
        SctMdpModel? prebuiltModel = null,
        int maxSteps = 1_000_000)
    {
        ArgumentNullException.ThrowIfNull(problem);
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(products), "Products must be positive.");
        config ??= new AdaptiveMdpConfig();

        var totalTimer = Stopwatch.StartNew();
        var model = prebuiltModel ?? SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var estimator = sharedEstimator ?? new AutoregressiveEventWeightEstimator(
            model.Events,
            config.WeightConfig,
            config.InitialWeights);

        var eventToId = new Dictionary<AbstractEvent, int>(model.Events.Length);
        for (int i = 0; i < model.Events.Length; i++)
            eventToId[model.Events[i]] = i;

        var currentSolution = ModifiedValueIterationSolver.Solve(
            model,
            config.Gamma,
            config.ValueTolerance,
            uncontrollableWeights: estimator.GetWeightsCopy(),
            initialValues: config.UseWarmStart ? warmStartSolution?.Values : null);
        estimator.MarkReplanned();

        int coldIter = currentSolution.Iterations;
        var replanHistory = new List<AdaptiveReplanEvent>();
        double replanMs = 0;

        var table = problem.Transitions;
        Dictionary<AbstractEvent, AbstractState> Logical(AbstractState s) =>
            table.TryGetValue(s, out var row) ? row : [];

        (AbstractEvent Event, double Value)[] Rank(AbstractState s)
        {
            if (!model.TryGetIndex(s, out int idx)) return [];
            var ranked = currentSolution.RankedActions(idx);
            var arr = new (AbstractEvent, double)[ranked.Length];
            for (int i = 0; i < ranked.Length; i++)
                arr[i] = (model.Events[ranked[i].EventId], ranked[i].Value);
            return arr;
        }

        void OnUncontrollable(AbstractEvent winner, IReadOnlyList<AbstractEvent> enabledU, double? obsDuration, double elapsedTime)
        {
            if (!eventToId.TryGetValue(winner, out int winId)) return;
            var uIds = new int[enabledU.Count];
            int k = 0;
            for (int i = 0; i < enabledU.Count; i++)
                if (eventToId.TryGetValue(enabledU[i], out int uid))
                    uIds[k++] = uid;

            estimator.ObserveUncontrollable(winId, uIds.AsSpan(0, k), obsDuration);
            if (estimator.ShouldReplan())
            {
                double shift = estimator.MaxRelativeChange;
                var rt = Stopwatch.StartNew();
                currentSolution = ModifiedValueIterationSolver.Solve(
                    model,
                    config.Gamma,
                    config.ValueTolerance,
                    uncontrollableWeights: estimator.GetWeightsCopy(),
                    initialValues: config.UseWarmStart ? currentSolution.Values : null);
                rt.Stop();
                estimator.MarkReplanned();
                replanMs += rt.Elapsed.TotalMilliseconds;
                replanHistory.Add(new AdaptiveReplanEvent(
                    estimator.TotalObservations,
                    elapsedTime,
                    shift,
                    currentSolution.Iterations,
                    currentSolution.Iterations,
                    rt.Elapsed.TotalMilliseconds));
            }
        }

        var (seq, makespan, obsCount) = RunTimedLoop(
            problem.InitialState,
            problem.TargetState,
            problem.InitialScheduler,
            problem.InitialRestrition(products),
            Logical,
            (s, e) => table[s][e],
            s => s.IsMarked,
            Rank,
            OnUncontrollable,
            durationModel,
            rng,
            dynamicDurationOverride,
            maxSteps);

        totalTimer.Stop();
        double avgWarmIter = replanHistory.Count > 0 ? replanHistory.Average(r => (double)r.Iterations) : 0;

        return new AdaptiveMdpRunResult(
            seq,
            makespan,
            replanHistory.Count,
            coldIter,
            coldIter,
            avgWarmIter,
            avgWarmIter,
            obsCount,
            totalTimer.Elapsed.TotalMilliseconds,
            replanMs,
            estimator.GetUncontrollableWeightMap(),
            replanHistory,
            FinalMonolithicSolution: currentSolution);
    }

    /// <summary>Runs adaptive modular Lagrangian MDP + TSG with online autoregressive weights and warm-start replanning.</summary>
    public static AdaptiveMdpRunResult RunModularLagrangian(
        IModularSchedulingProblem problem,
        int products,
        AdaptiveMdpConfig? config = null,
        IDurationModel? durationModel = null,
        Random? rng = null,
        Func<AbstractEvent, int, float>? dynamicDurationOverride = null,
        AutoregressiveEventWeightEstimator? sharedEstimator = null,
        LagrangianMdpSolution? warmStartSolution = null,
        ModularMdpDecomposition? prebuiltDecomp = null,
        int maxSteps = 1_000_000)
    {
        ArgumentNullException.ThrowIfNull(problem);
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(products), "Products must be positive.");
        config ??= new AdaptiveMdpConfig(UseModularLagrangian: true);

        var totalTimer = Stopwatch.StartNew();
        var decomp = prebuiltDecomp ?? ModularMdpDecomposition.FromProblem(problem);
        var estimator = sharedEstimator ?? new AutoregressiveEventWeightEstimator(
            decomp.Events,
            config.WeightConfig,
            config.InitialWeights);

        var coldCfg = new LagrangianMdpConfig(
            Gamma: config.Gamma,
            MaxSubgradientIterations: config.LagrangianColdIterations,
            LocalValueTolerance: config.ValueTolerance);
        var warmCfg = new LagrangianMdpConfig(
            Gamma: config.Gamma,
            MaxSubgradientIterations: config.LagrangianWarmIterations,
            InitialStepSize: 0.5,
            LocalValueTolerance: config.ValueTolerance);

        var currentSolution = LagrangianMdpSolver.Solve(
            decomp,
            warmStartSolution is not null && config.UseWarmStart ? warmCfg : coldCfg,
            uncontrollableWeights: estimator.GetWeightsCopy(),
            initialLocalValues: config.UseWarmStart ? warmStartSolution?.LocalValues : null,
            initialMultipliers: config.UseWarmStart ? warmStartSolution?.Multipliers : null);
        estimator.MarkReplanned();

        int coldIter = currentSolution.Iterations;
        int coldSweeps = currentSolution.TotalLocalSweeps;
        var replanHistory = new List<AdaptiveReplanEvent>();
        double replanMs = 0;

        Dictionary<AbstractEvent, AbstractState> Logical(ModularState s) =>
            problem.GetEnabledEvents(s).ToDictionary(e => e, _ => (AbstractState)null!);
        ModularState Step(ModularState s, AbstractEvent e) =>
            problem.TryTransition(s, e, out var next) && next is not null
                ? next
                : throw new InvalidOperationException($"Event {e} is disabled.");

        void OnUncontrollable(AbstractEvent winner, IReadOnlyList<AbstractEvent> enabledU, double? obsDuration, double elapsedTime)
        {
            if (!decomp.TryGetEventId(winner, out int winId)) return;
            var uIds = new int[enabledU.Count];
            int k = 0;
            for (int i = 0; i < enabledU.Count; i++)
                if (decomp.TryGetEventId(enabledU[i], out int uid))
                    uIds[k++] = uid;

            estimator.ObserveUncontrollable(winId, uIds.AsSpan(0, k), obsDuration);
            if (estimator.ShouldReplan())
            {
                double shift = estimator.MaxRelativeChange;
                var rt = Stopwatch.StartNew();
                currentSolution = LagrangianMdpSolver.Solve(
                    decomp,
                    config.UseWarmStart ? warmCfg : coldCfg,
                    uncontrollableWeights: estimator.GetWeightsCopy(),
                    initialLocalValues: config.UseWarmStart ? currentSolution.LocalValues : null,
                    initialMultipliers: config.UseWarmStart ? currentSolution.Multipliers : null);
                rt.Stop();
                estimator.MarkReplanned();
                replanMs += rt.Elapsed.TotalMilliseconds;
                replanHistory.Add(new AdaptiveReplanEvent(
                    estimator.TotalObservations,
                    elapsedTime,
                    shift,
                    currentSolution.Iterations,
                    currentSolution.TotalLocalSweeps,
                    rt.Elapsed.TotalMilliseconds));
            }
        }

        var (seq, makespan, obsCount) = RunTimedLoop(
            problem.InitialModularState,
            problem.TargetModularState,
            problem.InitialScheduler,
            problem.InitialModularRestriction(products),
            Logical,
            Step,
            s => s.IsMarked,
            s => currentSolution.RankActions(s),
            OnUncontrollable,
            durationModel,
            rng,
            dynamicDurationOverride,
            maxSteps);

        totalTimer.Stop();
        double avgWarmIter = replanHistory.Count > 0 ? replanHistory.Average(r => (double)r.Iterations) : 0;
        double avgWarmSweeps = replanHistory.Count > 0 ? replanHistory.Average(r => (double)r.LocalSweeps) : 0;

        return new AdaptiveMdpRunResult(
            seq,
            makespan,
            replanHistory.Count,
            coldIter,
            coldSweeps,
            avgWarmIter,
            avgWarmSweeps,
            obsCount,
            totalTimer.Elapsed.TotalMilliseconds,
            replanMs,
            estimator.GetUncontrollableWeightMap(),
            replanHistory,
            FinalLagrangianSolution: currentSolution);
    }

    /// <summary>Executes a fixed (non-adaptive) monolithic policy under the exact same duration model / override.</summary>
    public static (TimedSequence Sequence, double Makespan) RunStaticMonolithic(
        ISchedulingProblem problem,
        int products,
        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> rank,
        IDurationModel? durationModel = null,
        Random? rng = null,
        Func<AbstractEvent, int, float>? dynamicDurationOverride = null,
        int maxSteps = 1_000_000,
        IShield? shield = null,
        ShieldRunMetrics? shieldMetrics = null,
        bool passiveMonitorOnly = false,
        ShieldEmptyMaskPolicy emptyMaskPolicy = ShieldEmptyMaskPolicy.StrictAbort)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(rank);
        var table = problem.Transitions;
        Dictionary<AbstractEvent, AbstractState> Logical(AbstractState s) =>
            table.TryGetValue(s, out var row) ? row : [];

        var (seq, makespan, _) = RunTimedLoop(
            problem.InitialState,
            problem.TargetState,
            problem.InitialScheduler,
            problem.InitialRestrition(products),
            Logical,
            (s, e) => table[s][e],
            s => s.IsMarked,
            rank,
            null,
            durationModel,
            rng,
            dynamicDurationOverride,
            maxSteps,
            shield,
            shieldMetrics,
            passiveMonitorOnly,
            emptyMaskPolicy);
        return (seq, makespan);
    }

    /// <summary>Executes a fixed (non-adaptive) modular policy under the exact same duration model / override.</summary>
    public static (TimedSequence Sequence, double Makespan) RunStaticModular(
        IModularSchedulingProblem problem,
        int products,
        Func<ModularState, IReadOnlyList<(AbstractEvent Event, double Value)>> rank,
        IDurationModel? durationModel = null,
        Random? rng = null,
        Func<AbstractEvent, int, float>? dynamicDurationOverride = null,
        int maxSteps = 1_000_000)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(rank);
        Dictionary<AbstractEvent, AbstractState> Logical(ModularState s) =>
            problem.GetEnabledEvents(s).ToDictionary(e => e, _ => (AbstractState)null!);
        ModularState Step(ModularState s, AbstractEvent e) =>
            problem.TryTransition(s, e, out var next) && next is not null
                ? next
                : throw new InvalidOperationException($"Event {e} is disabled.");

        var (seq, makespan, _) = RunTimedLoop(
            problem.InitialModularState,
            problem.TargetModularState,
            problem.InitialScheduler,
            problem.InitialModularRestriction(products),
            Logical,
            Step,
            s => s.IsMarked,
            rank,
            null,
            durationModel,
            rng,
            dynamicDurationOverride,
            maxSteps);
        return (seq, makespan);
    }

    private static bool ControllablesDone(Restriction remaining) =>
        remaining.Counts.All(pair => !pair.Key.IsControllable || pair.Value == 0);

    internal static (TimedSequence Sequence, double Makespan, int UncontrollableCount) RunTimedLoop<TState>(
        TState initial,
        TState target,
        Scheduler initialScheduler,
        Restriction remaining,
        Func<TState, Dictionary<AbstractEvent, AbstractState>> logical,
        Func<TState, AbstractEvent, TState> step,
        Func<TState, bool> marked,
        Func<TState, IReadOnlyList<(AbstractEvent Event, double Value)>> rank,
        Action<AbstractEvent, IReadOnlyList<AbstractEvent>, double?, double>? onUncontrollable,
        IDurationModel? durationModel,
        Random? rng,
        Func<AbstractEvent, int, float>? dynamicDurationOverride,
        int maxSteps,
        IShield? shield = null,
        ShieldRunMetrics? shieldMetrics = null,
        bool passiveMonitorOnly = false,
        ShieldEmptyMaskPolicy emptyMaskPolicy = ShieldEmptyMaskPolicy.StrictAbort)
        where TState : class
    {
        var state = initial;
        var scheduler = initialScheduler;
        var sequence = new List<AbstractEvent>();
        var decisions = new List<(string, (AbstractEvent, double)[])>();
        var startTimes = new Dictionary<AbstractEvent, float>();
        int uncontrollableCount = 0;

        ShieldState? shieldState = null;
        if (shield is not null && initial is AbstractState initAbs)
        {
            if (shield is FmsMaxPlusShield fmsShield) fmsShield.ResetEpisode();
            shieldState = new ShieldState(
                initAbs,
                FmsMaxPlusShield.ExtractResourceDates(scheduler),
                new int[8],
                0,
                scheduler.ElapsedTime);
        }

        foreach (var (ev, clock) in scheduler.ActiveClocks)
            if (!ev.IsControllable && float.IsFinite(clock))
                startTimes[ev] = scheduler.ElapsedTime;

        IDurationModel? effectiveModel = null;
        Random? effectiveRng = null;
        if (durationModel is not null || dynamicDurationOverride is not null)
        {
            effectiveRng = rng ?? new Random(42);
            effectiveModel = dynamicDurationOverride is not null
                ? new DynamicOverrideDurationModel(durationModel, dynamicDurationOverride, () => uncontrollableCount)
                : durationModel;
        }

        for (int k = 0; k < maxSteps; k++)
        {
            if (ControllablesDone(remaining) && state.Equals(target) && marked(state))
                return (new TimedSequence(sequence.ToArray(), decisions, true), scheduler.ElapsedTime, uncontrollableCount);

            var enabled = logical(state);
            if (enabled.Count == 0) break;

            var ranking = rank(state).Where(r => enabled.ContainsKey(r.Event)).ToArray();
            decisions.Add((state.ToString() ?? string.Empty, ranking));
            var timed = scheduler.Enabled;

            if (shieldState is not null)
            {
                bool hasActiveUnctrl = false;
                foreach (var (ev, rem) in scheduler.ActiveClocks)
                    if (!ev.IsControllable && float.IsFinite(rem)) { hasActiveUnctrl = true; break; }
                shieldState = shieldState with
                {
                    ResourceDates = FmsMaxPlusShield.ExtractResourceDates(scheduler),
                    CurrentTime = scheduler.ElapsedTime,
                    HasActiveUncontrollableTasks = hasActiveUnctrl
                };
            }

            AbstractEvent? chosen = null;
            AbstractEvent? firstFeasibleControllable = null;
            bool countedDecision = false;
            foreach (var (e, _) in ranking)
            {
                if (!e.IsControllable) break; // dynamic truncation: wait for the plant
                if (!timed.Contains(e) || !remaining.CanFire(e)) continue;

                firstFeasibleControllable ??= e;
                if (shield is null || shieldState is null || passiveMonitorOnly)
                {
                    chosen = e;
                    break;
                }

                if (!countedDecision && shieldMetrics is not null)
                {
                    shieldMetrics.TotalDecisions++;
                    countedDecision = true;
                }

                var evalSw = shieldMetrics is not null ? Stopwatch.StartNew() : null;
                var decision = shield.Evaluate(shieldState, e);
                if (evalSw is not null && shieldMetrics is not null)
                {
                    evalSw.Stop();
                    shieldMetrics.TotalDecisionMilliseconds += evalSw.Elapsed.TotalMilliseconds;
                }

                if (decision.Allowed)
                {
                    chosen = e;
                    if (shieldMetrics is not null &&
                        (decision.Verdict == ShieldVerdict.AllowedOutsideEnvelope
                         || !double.IsFinite(decision.EnvelopeExcess)
                         || decision.EnvelopeExcess > 1e-9))
                        shieldMetrics.OutsideEnvelopeDecisions++;
                    break;
                }

                if (shieldMetrics is not null)
                {
                    if (Equals(e, firstFeasibleControllable)) shieldMetrics.Interventions++;
                    if (decision.Verdict == ShieldVerdict.DeniedNoProgress)
                        shieldMetrics.NoProgressRejections++;
                    else if (decision.Verdict is ShieldVerdict.DeniedBlocking or ShieldVerdict.DeniedDisabled)
                        shieldMetrics.LivenessRejections++;
                    else if (decision.Verdict is ShieldVerdict.DeniedEnvelope or ShieldVerdict.DeniedNotCertified)
                        shieldMetrics.RateEnvelopeRejections++;
                }
            }

            if (chosen is null)
            {
                chosen = enabled.Keys.Where(e => !e.IsControllable && timed.Contains(e))
                    .OrderBy(e => scheduler[e]).ThenBy(e => e.ToString(), StringComparer.Ordinal).FirstOrDefault();
                if (chosen is not null && firstFeasibleControllable is not null && shield is not null && !passiveMonitorOnly && shieldMetrics is not null)
                    shieldMetrics.WaitFallbacks++;
            }
            // Certified continuation (T3b): empty ranked mask, no active uncontrollable completion.
            // Execute the shield's rank-descending continuation; never fall back to a denied policy proposal.
            if (chosen is null && firstFeasibleControllable is not null
                && shield is not null && shieldState is not null && !passiveMonitorOnly
                && emptyMaskPolicy == ShieldEmptyMaskPolicy.CertifiedContinuation)
            {
                var rankedCtrls = ranking.Where(r => r.Event.IsControllable && timed.Contains(r.Event) && remaining.CanFire(r.Event))
                    .Select(r => r.Event).ToArray();
                if (shield.TryCertifiedContinuation(shieldState, rankedCtrls, out var continuation, out bool outside)
                    && continuation is not null && enabled.ContainsKey(continuation) && continuation.IsControllable && timed.Contains(continuation) && remaining.CanFire(continuation))
                {
                    chosen = continuation;
                    if (shieldMetrics is not null)
                    {
                        shieldMetrics.CertifiedContinuations++;
                        if (outside) shieldMetrics.OutsideEnvelopeDecisions++;
                    }
                }
                else
                {
                    if (shieldMetrics is not null) shieldMetrics.StrictShieldAborts++;
                    break;
                }
            }
            // Explicit empty-mask contract: StrictAbort never executes a denied action; FailOpenWithOverride logs an explicit shield-override violation.
            if (chosen is null && firstFeasibleControllable is not null)
            {
                if (shield is not null && !passiveMonitorOnly && emptyMaskPolicy == ShieldEmptyMaskPolicy.StrictAbort)
                {
                    if (shieldMetrics is not null) shieldMetrics.StrictShieldAborts++;
                    break;
                }
                chosen = firstFeasibleControllable;
                if (shield is not null && !passiveMonitorOnly && shieldMetrics is not null)
                {
                    shieldMetrics.ForcedBypasses++;
                    shieldMetrics.ShieldOverrideViolations++;
                }
            }
            if (chosen is null) break;

            // Capture enabled uncontrollable events before advancing, for competing-risks observation.
            List<AbstractEvent>? enabledUncontrollables = null;
            if (!chosen.IsControllable && onUncontrollable is not null)
            {
                enabledUncontrollables = [];
                foreach (var ev in enabled.Keys)
                    if (!ev.IsControllable)
                        enabledUncontrollables.Add(ev);
            }

            var nextScheduler = effectiveModel is not null
                ? scheduler.Update(chosen, effectiveModel, effectiveRng!)
                : scheduler.Update(chosen);

            double? observedDuration = null;
            if (!chosen.IsControllable)
            {
                uncontrollableCount++;
                if (startTimes.TryGetValue(chosen, out float tStart))
                {
                    observedDuration = Math.Max(0.0, nextScheduler.ElapsedTime - tStart);
                    startTimes.Remove(chosen);
                }
            }

            if (scheduler.TimeTable.TryGetValue(chosen, out var rules))
            {
                foreach (var (end, _) in rules)
                    if (!end.IsControllable)
                        startTimes[end] = nextScheduler.ElapsedTime;
            }

            if (chosen.IsControllable && shieldMetrics is not null && shield is not null && !passiveMonitorOnly)
                shieldMetrics.ExecutedControllableDecisions++;
            sequence.Add(chosen);
            state = step(state, chosen);
            scheduler = nextScheduler;
            if (chosen.IsControllable) remaining = remaining.Update(chosen);

            if (shield is not null && shieldState is not null && state is AbstractState nextAbs)
            {
                shieldState = shield.Advance(
                    shieldState,
                    chosen,
                    FmsMaxPlusShield.ExtractResourceDates(scheduler),
                    null,
                    nextAbs,
                    scheduler.ElapsedTime,
                    null);

                if (!chosen.IsControllable && shieldMetrics is not null)
                {
                    var mon = shield.Monitor(shieldState, chosen);
                    shieldMetrics.Checkpoints++;
                    if (mon.EnvelopeExcess > 1e-6)
                    {
                        shieldMetrics.EnvelopeViolations++;
                        double exPeriods = mon.CertifiedPeriod > 0 ? mon.EnvelopeExcess / mon.CertifiedPeriod : 0.0;
                        if (exPeriods > shieldMetrics.MaxEnvelopeExcessInPeriods)
                            shieldMetrics.MaxEnvelopeExcessInPeriods = exPeriods;
                    }
                }
            }

            if (!chosen.IsControllable && onUncontrollable is not null && enabledUncontrollables is not null)
                onUncontrollable(chosen, enabledUncontrollables, observedDuration, scheduler.ElapsedTime);
        }

        return (new TimedSequence(sequence.ToArray(), decisions, false), scheduler.ElapsedTime, uncontrollableCount);
    }

    private sealed class DynamicOverrideDurationModel(
        IDurationModel? inner,
        Func<AbstractEvent, int, float> overrideFn,
        Func<int> getStep) : IDurationModel
    {
        public float Sample(AbstractEvent startEvent, AbstractEvent endEvent, float nominalDuration, Random rng)
        {
            float overridden = overrideFn(endEvent, getStep());
            float dt = float.IsFinite(overridden) && overridden > 0f ? overridden : nominalDuration;
            return inner is not null ? inner.Sample(startEvent, endEvent, dt, rng) : dt;
        }

        public float ExpectedDuration(AbstractEvent startEvent, AbstractEvent endEvent, float nominalDuration)
        {
            float overridden = overrideFn(endEvent, getStep());
            float dt = float.IsFinite(overridden) && overridden > 0f ? overridden : nominalDuration;
            return inner is not null ? inner.ExpectedDuration(startEvent, endEvent, dt) : dt;
        }
    }
}

/// <summary>
/// Adaptive Autoregressive MDP planning algorithm registered on the CLI as <c>amdp</c> (<c>adaptive-mdp</c>).
/// </summary>
public sealed class AdaptiveMdpPlanningAlgorithm : IPlanningAlgorithm
{
    private readonly AdaptiveMdpConfig _config;

    /// <summary>Creates an adaptive autoregressive MDP planner.</summary>
    public AdaptiveMdpPlanningAlgorithm(AdaptiveMdpConfig? config = null) =>
        _config = config ?? new AdaptiveMdpConfig();

    /// <inheritdoc/>
    public string Name => _config.UseModularLagrangian ? "AdaptiveMDP-Lag" : "AdaptiveMDP";

    /// <inheritdoc/>
    public string Description =>
        "Adaptive autoregressive SCT-MDP learning uncontrollable event weights online with warm-start replanning.";

    /// <summary>Detailed metrics from the most recent <see cref="Solve"/> call.</summary>
    public AdaptiveMdpRunResult? LastRun { get; private set; }

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        int products = options?.Products ?? 1;
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(options), "Products must be positive.");

        var timer = Stopwatch.StartNew();
        AdaptiveMdpRunResult run;
        int statesVisited;

        if (_config.UseModularLagrangian && problem is IModularSchedulingProblem modular && modular.LocalSupervisors.Count > 0)
        {
            run = AdaptiveTimedSequenceGeneration.RunModularLagrangian(modular, products, _config);
            statesVisited = run.FinalLagrangianSolution?.Decomposition.TotalLocalStates ?? 0;
        }
        else
        {
            run = AdaptiveTimedSequenceGeneration.RunMonolithic(problem, products, _config);
            statesVisited = run.FinalMonolithicSolution?.Model.StateCount ?? 0;
        }

        if (!run.Sequence.Completed)
            throw new InvalidOperationException("Adaptive MDP could not complete the requested batch.");
        timer.Stop();

        LastRun = run;
        var metadata = new Dictionary<string, object>
        {
            ["Mode"] = _config.UseModularLagrangian && problem is IModularSchedulingProblem ? "Modular-Lagrangian" : "Monolithic-MVI",
            ["WeightUpdateMode"] = (_config.WeightConfig?.Mode ?? WeightUpdateMode.Hybrid).ToString(),
            ["ReplanCount"] = run.ReplanCount,
            ["ColdStartIterations"] = run.ColdStartIterations,
            ["AverageWarmStartIterations"] = run.AverageWarmStartIterations,
            ["TotalUncontrollableObservations"] = run.TotalUncontrollableObservations,
            ["ReplanMilliseconds"] = run.ReplanMilliseconds,
            ["Gamma"] = _config.Gamma
        };

        return PlanningHelper.BuildResult(Name, problem, run.Sequence.Sequence, timer.Elapsed.TotalMilliseconds,
            statesVisited, options, metadata);
    }
}
