using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Shield;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Configuration for <see cref="SemiMdpTimedSequenceGeneration"/> and <see cref="SemiMdpPlanningAlgorithm"/>.</summary>
public sealed record SemiMdpConfig(
    double Gamma = ModifiedValueIterationSolver.DefaultGamma,
    double? Beta = null,
    double ControllableDiscount = SemiMdpValueIterationSolver.DefaultControllableDiscount,
    bool Adaptive = false,
    bool UseModularLagrangian = false,
    AdaptiveWeightConfig? WeightConfig = null,
    double ValueTolerance = 1e-6,
    int LagrangianColdIterations = 250,
    int LagrangianWarmIterations = 60,
    bool UseWarmStart = true);

/// <summary>Measured outcome of a static or adaptive continuous-time SMDP timed execution.</summary>
public sealed record SemiMdpRunResult(
    TimedSequence Sequence,
    double Makespan,
    double Beta,
    int ReplanCount,
    int ColdStartIterations,
    int ColdStartLocalSweeps,
    double AverageWarmStartIterations,
    double AverageWarmStartLocalSweeps,
    int TotalUncontrollableObservations,
    double SolveMilliseconds,
    double ReplanMilliseconds,
    IReadOnlyDictionary<AbstractEvent, double> FinalRates,
    IReadOnlyList<AdaptiveReplanEvent> ReplanHistory,
    SemiMdpSolution? FinalMonolithicSolution = null,
    LagrangianSemiMdpSolution? FinalLagrangianSolution = null);

/// <summary>
/// Continuous-Time Semi-MDP (SMDP) Timed Sequence Generation, supporting both static nominal-rate SMDP
/// and online adaptive SMDP coupled with <see cref="AutoregressiveEventWeightEstimator"/> and warm-start replanning.
/// </summary>
public static class SemiMdpTimedSequenceGeneration
{
    private static readonly AdaptiveWeightConfig DefaultAdaptiveWeightConfig =
        new(Mode: WeightUpdateMode.DurationEwma);

    /// <summary>Runs monolithic continuous-time SMDP + TSG (static or online adaptive with warm-start).</summary>
    public static SemiMdpRunResult RunMonolithic(
        ISchedulingProblem problem,
        int products,
        SemiMdpConfig? config = null,
        IDurationModel? durationModel = null,
        Random? rng = null,
        Func<AbstractEvent, int, float>? dynamicDurationOverride = null,
        AutoregressiveEventWeightEstimator? sharedEstimator = null,
        SemiMdpSolution? warmStartSolution = null,
        SctMdpModel? prebuiltModel = null,
        int maxSteps = 1_000_000,
        IShield? shield = null,
        ShieldRunMetrics? shieldMetrics = null,
        bool passiveMonitorOnly = false,
        ShieldEmptyMaskPolicy emptyMaskPolicy = ShieldEmptyMaskPolicy.StrictAbort)
    {
        ArgumentNullException.ThrowIfNull(problem);
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(products), "Products must be positive.");
        config ??= new SemiMdpConfig();

        var totalTimer = Stopwatch.StartNew();
        var model = prebuiltModel ?? SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var nominalDurations = SemiMdpValueIterationSolver.ExtractNominalDurations(problem, model.Events);
        double beta = config.Beta ?? SemiMdpValueIterationSolver.CalibrateBeta(nominalDurations, model.Uncontrollable, config.Gamma);

        var estimator = sharedEstimator ?? new AutoregressiveEventWeightEstimator(
            model.Events,
            config.WeightConfig ?? DefaultAdaptiveWeightConfig);

        var eventToId = new Dictionary<AbstractEvent, int>(model.Events.Length);
        for (int i = 0; i < model.Events.Length; i++)
            eventToId[model.Events[i]] = i;

        var currentRates = config.Adaptive
            ? estimator.GetEstimatedRates(nominalDurations)
            : SemiMdpValueIterationSolver.RatesFromDurations(nominalDurations, model.Uncontrollable);
        var lastReplanRates = (double[])currentRates.Clone();

        var currentSolution = SemiMdpValueIterationSolver.Solve(
            model,
            currentRates,
            beta,
            config.ControllableDiscount,
            config.ValueTolerance,
            initialValues: config.UseWarmStart ? warmStartSolution?.Values : null);
        estimator.MarkReplanned();

        int coldIter = currentSolution.Iterations;
        var replanHistory = new List<AdaptiveReplanEvent>();
        double replanMs = 0;

        var table = problem.Transitions;
        Dictionary<AbstractEvent, AbstractState> Logical(AbstractState s) => table[s];
        AbstractState Step(AbstractState s, AbstractEvent e) => table[s][e];

        IReadOnlyList<(AbstractEvent Event, double Value)> Rank(AbstractState s)
        {
            if (!model.TryGetIndex(s, out int idx)) return [];
            var ranked = currentSolution.RankedActions(idx);
            var list = new (AbstractEvent, double)[ranked.Length];
            for (int i = 0; i < ranked.Length; i++)
                list[i] = (model.Events[ranked[i].EventId], ranked[i].Value);
            return list;
        }

        void OnUncontrollable(AbstractEvent winner, IReadOnlyList<AbstractEvent> enabledU, double? obsDuration, double elapsedTime)
        {
            if (!config.Adaptive) return;
            if (!eventToId.TryGetValue(winner, out int winId)) return;
            var uIds = new int[enabledU.Count];
            int k = 0;
            for (int i = 0; i < enabledU.Count; i++)
                if (eventToId.TryGetValue(enabledU[i], out int id))
                    uIds[k++] = id;

            estimator.ObserveUncontrollable(winId, uIds.AsSpan(0, k), obsDuration);
            currentRates = estimator.GetEstimatedRates(nominalDurations);
            if (!estimator.ShouldReplanForRates(currentRates, lastReplanRates, out double shift)) return;

            var sw = Stopwatch.StartNew();
            currentSolution = SemiMdpValueIterationSolver.Solve(
                model,
                currentRates,
                beta,
                config.ControllableDiscount,
                config.ValueTolerance,
                initialValues: config.UseWarmStart ? currentSolution.Values : null);
            sw.Stop();

            estimator.MarkReplanned();
            Array.Copy(currentRates, lastReplanRates, currentRates.Length);
            replanMs += sw.Elapsed.TotalMilliseconds;
            replanHistory.Add(new AdaptiveReplanEvent(
                estimator.TotalObservations,
                elapsedTime,
                shift,
                currentSolution.Iterations,
                0,
                sw.Elapsed.TotalMilliseconds));
        }

        var (seq, makespan, obsCount) = AdaptiveTimedSequenceGeneration.RunTimedLoop(
            problem.InitialState,
            problem.TargetState,
            problem.InitialScheduler,
            problem.InitialRestriction(products),
            Logical,
            Step,
            s => s.IsMarked,
            Rank,
            config.Adaptive ? OnUncontrollable : null,
            durationModel,
            rng,
            dynamicDurationOverride,
            maxSteps,
            shield,
            shieldMetrics,
            passiveMonitorOnly,
            emptyMaskPolicy);

        totalTimer.Stop();
        double avgWarmIter = replanHistory.Count > 0 ? replanHistory.Average(r => r.Iterations) : 0.0;
        var finalRates = new Dictionary<AbstractEvent, double>();
        for (int i = 0; i < model.Events.Length; i++)
            if (model.Uncontrollable[i])
                finalRates[model.Events[i]] = currentRates[i];

        return new SemiMdpRunResult(
            seq,
            makespan,
            beta,
            replanHistory.Count,
            coldIter,
            0,
            avgWarmIter,
            0.0,
            obsCount,
            totalTimer.Elapsed.TotalMilliseconds,
            replanMs,
            finalRates,
            replanHistory,
            FinalMonolithicSolution: currentSolution);
    }

    /// <summary>Runs modular Lagrangian continuous-time SMDP + TSG (static or online adaptive with warm-start).</summary>
    public static SemiMdpRunResult RunModularLagrangian(
        IModularSchedulingProblem problem,
        int products,
        SemiMdpConfig? config = null,
        IDurationModel? durationModel = null,
        Random? rng = null,
        Func<AbstractEvent, int, float>? dynamicDurationOverride = null,
        AutoregressiveEventWeightEstimator? sharedEstimator = null,
        LagrangianSemiMdpSolution? warmStartSolution = null,
        ModularMdpDecomposition? prebuiltDecomposition = null,
        int maxSteps = 1_000_000)
    {
        ArgumentNullException.ThrowIfNull(problem);
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(products), "Products must be positive.");
        config ??= new SemiMdpConfig(UseModularLagrangian: true);

        var totalTimer = Stopwatch.StartNew();
        var decomp = prebuiltDecomposition ?? ModularMdpDecomposition.FromProblem(problem);
        var nominalDurations = SemiMdpValueIterationSolver.ExtractNominalDurations(problem.InitialScheduler, decomp.Events);
        var isUnctrl = decomp.IsControllable.Select(c => !c).ToArray();
        double beta = config.Beta ?? SemiMdpValueIterationSolver.CalibrateBeta(nominalDurations, isUnctrl, config.Gamma);

        var estimator = sharedEstimator ?? new AutoregressiveEventWeightEstimator(
            decomp.Events,
            config.WeightConfig ?? DefaultAdaptiveWeightConfig);

        var eventToId = new Dictionary<AbstractEvent, int>(decomp.Events.Length);
        for (int i = 0; i < decomp.Events.Length; i++)
            eventToId[decomp.Events[i]] = i;

        var currentRates = config.Adaptive
            ? estimator.GetEstimatedRates(nominalDurations)
            : SemiMdpValueIterationSolver.RatesFromDurations(nominalDurations, isUnctrl);
        var lastReplanRates = (double[])currentRates.Clone();

        var coldLagCfg = new LagrangianSemiMdpConfig(
            Beta: beta,
            Gamma: config.Gamma,
            ControllableDiscount: config.ControllableDiscount,
            MaxSubgradientIterations: config.LagrangianColdIterations,
            LocalValueTolerance: Math.Min(config.ValueTolerance, 1e-8));
        var warmLagCfg = new LagrangianSemiMdpConfig(
            Beta: beta,
            Gamma: config.Gamma,
            ControllableDiscount: config.ControllableDiscount,
            MaxSubgradientIterations: config.LagrangianWarmIterations,
            InitialStepSize: 0.5,
            LocalValueTolerance: Math.Min(config.ValueTolerance, 1e-8));

        var currentSolution = LagrangianSemiMdpSolver.Solve(
            decomp,
            currentRates,
            coldLagCfg,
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
                : throw new InvalidOperationException($"Event {e} is not enabled in modular state {s}.");

        IReadOnlyList<(AbstractEvent Event, double Value)> Rank(ModularState s) =>
            currentSolution.RankActions(s);

        void OnUncontrollable(AbstractEvent winner, IReadOnlyList<AbstractEvent> enabledU, double? obsDuration, double elapsedTime)
        {
            if (!config.Adaptive) return;
            if (!eventToId.TryGetValue(winner, out int winId)) return;
            var uIds = new int[enabledU.Count];
            int k = 0;
            for (int i = 0; i < enabledU.Count; i++)
                if (eventToId.TryGetValue(enabledU[i], out int id))
                    uIds[k++] = id;

            estimator.ObserveUncontrollable(winId, uIds.AsSpan(0, k), obsDuration);
            currentRates = estimator.GetEstimatedRates(nominalDurations);
            if (!estimator.ShouldReplanForRates(currentRates, lastReplanRates, out double shift)) return;

            var sw = Stopwatch.StartNew();
            currentSolution = LagrangianSemiMdpSolver.Solve(
                decomp,
                currentRates,
                config.UseWarmStart ? warmLagCfg : coldLagCfg,
                initialLocalValues: config.UseWarmStart ? currentSolution.LocalValues : null,
                initialMultipliers: config.UseWarmStart ? currentSolution.Multipliers : null);
            sw.Stop();

            estimator.MarkReplanned();
            Array.Copy(currentRates, lastReplanRates, currentRates.Length);
            replanMs += sw.Elapsed.TotalMilliseconds;
            replanHistory.Add(new AdaptiveReplanEvent(
                estimator.TotalObservations,
                elapsedTime,
                shift,
                currentSolution.Iterations,
                currentSolution.TotalLocalSweeps,
                sw.Elapsed.TotalMilliseconds));
        }

        var (seq, makespan, obsCount) = AdaptiveTimedSequenceGeneration.RunTimedLoop(
            problem.InitialModularState,
            problem.TargetModularState,
            problem.InitialScheduler,
            problem.InitialModularRestriction(products),
            Logical,
            Step,
            s => s.IsMarked,
            Rank,
            config.Adaptive ? OnUncontrollable : null,
            durationModel,
            rng,
            dynamicDurationOverride,
            maxSteps);

        totalTimer.Stop();
        double avgWarmIter = replanHistory.Count > 0 ? replanHistory.Average(r => r.Iterations) : 0.0;
        double avgWarmSweeps = replanHistory.Count > 0 ? replanHistory.Average(r => r.LocalSweeps) : 0.0;
        var finalRates = new Dictionary<AbstractEvent, double>();
        for (int i = 0; i < decomp.Events.Length; i++)
            if (!decomp.IsControllable[i])
                finalRates[decomp.Events[i]] = currentRates[i];

        return new SemiMdpRunResult(
            seq,
            makespan,
            beta,
            replanHistory.Count,
            coldIter,
            coldSweeps,
            avgWarmIter,
            avgWarmSweeps,
            obsCount,
            totalTimer.Elapsed.TotalMilliseconds,
            replanMs,
            finalRates,
            replanHistory,
            FinalLagrangianSolution: currentSolution);
    }
}

/// <summary>
/// Continuous-Time Semi-MDP planning algorithm registered on the CLI as <c>smdp</c> (<c>semi-mdp</c>)
/// and <c>asmdp</c> (<c>adaptive-smdp</c>).
/// </summary>
public sealed class SemiMdpPlanningAlgorithm : IPlanningAlgorithm
{
    private readonly SemiMdpConfig _config;

    /// <summary>Creates a static or adaptive continuous-time SMDP planner.</summary>
    public SemiMdpPlanningAlgorithm(SemiMdpConfig? config = null) =>
        _config = config ?? new SemiMdpConfig();

    /// <inheritdoc/>
    public string Name => (_config.Adaptive, _config.UseModularLagrangian) switch
    {
        (false, false) => "SemiMDP",
        (false, true) => "SemiMDP-Lag",
        (true, false) => "AdaptiveSemiMDP",
        (true, true) => "AdaptiveSemiMDP-Lag"
    };

    /// <inheritdoc/>
    public string Description => _config.Adaptive
        ? "Adaptive continuous-time Semi-MDP learning hazard rates online with warm-start replanning."
        : "Static continuous-time Semi-MDP using nominal hazard rates and scale-free discount rate beta.";

    /// <summary>Detailed metrics from the most recent <see cref="Solve"/> call.</summary>
    public SemiMdpRunResult? LastRun { get; private set; }

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        int products = options?.Products ?? 1;
        if (products <= 0) throw new ArgumentOutOfRangeException(nameof(options), "Products must be positive.");

        var timer = Stopwatch.StartNew();
        SemiMdpRunResult run;
        int statesVisited;

        if (_config.UseModularLagrangian && problem is IModularSchedulingProblem modular && modular.LocalSupervisors.Count > 0)
        {
            run = SemiMdpTimedSequenceGeneration.RunModularLagrangian(modular, products, _config);
            statesVisited = run.FinalLagrangianSolution?.Decomposition.TotalLocalStates ?? 0;
        }
        else
        {
            run = SemiMdpTimedSequenceGeneration.RunMonolithic(problem, products, _config);
            statesVisited = run.FinalMonolithicSolution?.Model.StateCount ?? 0;
        }

        if (!run.Sequence.Completed)
            throw new InvalidOperationException($"{Name} could not complete the requested batch.");
        timer.Stop();

        LastRun = run;
        var metadata = new Dictionary<string, object>
        {
            ["Mode"] = _config.UseModularLagrangian && problem is IModularSchedulingProblem ? "Modular-Lagrangian-SMDP" : "Monolithic-SMDP",
            ["Adaptive"] = _config.Adaptive,
            ["Beta"] = run.Beta,
            ["Gamma"] = _config.Gamma,
            ["ControllableDiscount"] = _config.ControllableDiscount,
            ["ReplanCount"] = run.ReplanCount,
            ["ColdStartIterations"] = run.ColdStartIterations,
            ["AverageWarmStartIterations"] = run.AverageWarmStartIterations,
            ["TotalUncontrollableObservations"] = run.TotalUncontrollableObservations,
            ["ReplanMilliseconds"] = run.ReplanMilliseconds
        };

        return PlanningHelper.BuildResult(Name, problem, run.Sequence.Sequence, timer.Elapsed.TotalMilliseconds,
            statesVisited, options, metadata);
    }
}
