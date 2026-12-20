using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Mpsc;

/// <summary>
/// Model Predictive Supervisory Control (MPSC) receding-horizon scheduler over monolithic or
/// local-modular DES supervisors.
/// </summary>
/// <remarks>
/// Implements receding-horizon optimization under formal supervisory admissibility, inspired by
/// M. P. Loures, "Hierarchical UTM via Model Predictive Supervisory Control" (PPGEE/UFMG, 2026),
/// Chapters 4, 7, and 8. At each decision step, explores formally admissible transitions up to
/// prediction horizon Np, minimizes multi-objective / time-varying cost, applies the first Nc
/// controllable events, advances the timed system, and replans online.
/// </remarks>
public sealed class MpscPlanningAlgorithm : IPlanningAlgorithm
{
    private readonly MpscConfig _config;
    private readonly ITimeVaryingCostModel _costModel;

    /// <summary>Creates an MPSC planner with the given configuration and optional time-varying cost model.</summary>
    public MpscPlanningAlgorithm(MpscConfig? config = null, ITimeVaryingCostModel? costModel = null)
    {
        _config = config ?? new MpscConfig();
        _config.Validate();
        _costModel = costModel ?? new DefaultMpscCostModel();
    }

    /// <inheritdoc/>
    public string Name => "MPSC";

    /// <inheritdoc/>
    public string Description =>
        $"Model Predictive Supervisory Control (Np={_config.PredictionHorizon}, Nc={_config.ControlHorizon}, beam={_config.BeamWidth}).";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        options ??= new PlanningOptions();

        bool useModular = (_config.UseModularSupervisors || options.UseModularSupervisors)
            && problem is IModularSchedulingProblem;

        // Automatically use modular engine when monolithic supervisor is not built.
        if (!useModular && problem is IModularSchedulingProblem)
        {
            try
            {
                _ = problem.Supervisor;
            }
            catch (InvalidOperationException)
            {
                useModular = true;
            }
        }

        Restriction restriction;
        int maxDepth;
        if (useModular && problem is IModularSchedulingProblem modProblem && options.ProductBatch is null)
        {
            int products = options.Products;
            ArgumentOutOfRangeException.ThrowIfNegative(products);
            restriction = modProblem.InitialModularRestriction(products);
            maxDepth = checked(modProblem.Depth * products);
        }
        else
        {
            (restriction, maxDepth) = PlanningHelper.ResolveBatch(problem, options);
        }

        var energyProfile = options.EnergyProfile ?? (problem as IEnergyAwareProblem)?.EnergyProfile;
        var resourceMap = (problem as IResourceMappedProblem)?.ResourceMap;
        var durationByStart = BuildDurationLookup(problem.InitialScheduler);
        var eventToResource = BuildEventToResourceLookup(resourceMap);

        var timer = Stopwatch.StartNew();

        if (useModular && problem is IModularSchedulingProblem modular)
        {
            var (sequence, replanSteps, evaluatedNodes, objectiveCost) = RunRecedingHorizon(
                modular.InitialModularState,
                modular.TargetModularState,
                modular.InitialScheduler,
                restriction,
                maxDepth,
                s => modular.GetEnabledEvents(s),
                (s, e) => modular.TryTransition(s, e, out var next) ? next : null,
                s => (int)s.ActiveTasks,
                energyProfile,
                resourceMap,
                durationByStart,
                eventToResource,
                options.MaxTimeMs,
                timer);

            timer.Stop();
            var metadata = BuildMetadata(replanSteps, evaluatedNodes, objectiveCost, usedModular: true);
            var trace = TimedSequenceSimulator.SimulateModular(modular, sequence, energyProfile: options.EnergyProfile,
                durationModel: options.DurationModel, rng: new Random(options.Seed), autoCompleteUncontrollables: false);
            var events = trace.Steps.Select(step => step.Event).ToArray();
            var validation = options.ValidateResult
                ? SequenceValidator.ValidateModular(modular, events, batchRestriction: restriction,
                    checkTiming: options.DurationModel is null or DeterministicDurationModel)
                : null;
            var metrics = ScheduleMetricsCalculator.Compute(Name, trace, validation, timer.Elapsed.TotalMilliseconds);
            return new PlanningResult(Name, events, trace.Makespan, trace.TotalEnergy, timer.Elapsed.TotalMilliseconds,
                evaluatedNodes, metrics, validation, trace, metadata);
        }
        else
        {
            var transitions = problem.Transitions;
            var (sequence, replanSteps, evaluatedNodes, objectiveCost) = RunRecedingHorizon(
                problem.InitialState,
                problem.TargetState,
                problem.InitialScheduler,
                restriction,
                maxDepth,
                s => transitions.TryGetValue(s, out var map) ? map.Keys : Array.Empty<AbstractEvent>(),
                (s, e) => transitions.TryGetValue(s, out var map) && map.TryGetValue(e, out var next) ? next : null,
                s => (int)s.ActiveTasks(),
                energyProfile,
                resourceMap,
                durationByStart,
                eventToResource,
                options.MaxTimeMs,
                timer);

            timer.Stop();
            var metadata = BuildMetadata(replanSteps, evaluatedNodes, objectiveCost, usedModular: false);
            return PlanningHelper.BuildResult(Name, problem, sequence, timer.Elapsed.TotalMilliseconds,
                evaluatedNodes, options, metadata, batchRestriction: restriction, autoCompleteUncontrollables: false);
        }
    }

    private (AbstractEvent[] Sequence, int ReplanSteps, long EvaluatedNodes, double ObjectiveCost)
        RunRecedingHorizon<TState>(
            TState initialState,
            TState targetState,
            Scheduler initialScheduler,
            Restriction initialRestriction,
            int maxDepth,
            Func<TState, IEnumerable<AbstractEvent>> getEnabled,
            Func<TState, AbstractEvent, TState?> tryStep,
            Func<TState, int> getActiveTasks,
            EnergyProfile? energyProfile,
            ResourceMap? resourceMap,
            Dictionary<AbstractEvent, float> durationByStart,
            Dictionary<AbstractEvent, string> eventToResource,
            int? maxTimeMs,
            Stopwatch timer)
        where TState : notnull
    {
        var state = initialState;
        var scheduler = initialScheduler;
        var restriction = initialRestriction;
        var sequence = new List<AbstractEvent>(Math.Max(16, maxDepth));

        int replanSteps = 0;
        long totalEvaluatedNodes = 0;
        double totalObjectiveCost = 0.0;
        int safetyLimit = Math.Max(maxDepth * 4 + 32, 128);

        while (!(restriction.IsEmpty && EqualityComparer<TState>.Default.Equals(state, targetState)))
        {
            if (sequence.Count >= safetyLimit)
                throw new InvalidOperationException("MPSC exceeded safety step limit without reaching target state.");

            var enabled = getEnabled(state).ToList();
            if (enabled.Count == 0)
                throw new InvalidOperationException("MPSC reached a supervisor deadlock state.");

            // 1. Fire any due uncontrollable event (clock == 0) immediately.
            var dueUncontrollable = enabled.FirstOrDefault(e => !e.IsControllable && scheduler[e] == 0f);
            if (dueUncontrollable is not null)
            {
                ApplyEvent(dueUncontrollable, 0, ref state, ref scheduler, ref restriction, ref totalObjectiveCost,
                    sequence, tryStep, getActiveTasks, energyProfile, resourceMap);
                continue;
            }

            // 2. Check admissible controllable events. If none are available, advance directly to next uncontrollable completion.
            var admissibleControllables = enabled.Where(e => e.IsControllable && restriction.CanFire(e)).ToList();
            if (admissibleControllables.Count == 0)
            {
                var nextUncontrollable = enabled
                    .Where(e => !e.IsControllable && !float.IsPositiveInfinity(scheduler[e]))
                    .OrderBy(e => scheduler[e])
                    .FirstOrDefault();

                if (nextUncontrollable is null)
                    throw new InvalidOperationException("MPSC found neither admissible controllable events nor active uncontrollable completions.");

                ApplyEvent(nextUncontrollable, 0, ref state, ref scheduler, ref restriction, ref totalObjectiveCost,
                    sequence, tryStep, getActiveTasks, energyProfile, resourceMap);
                continue;
            }

            // 3. Receding-horizon lookahead optimization over prediction horizon Np.
            replanSteps++;
            var (bestPath, expanded) = SearchHorizon(
                state, targetState, scheduler, restriction, sequence.Count,
                getEnabled, tryStep, getActiveTasks, energyProfile, resourceMap, durationByStart,
                eventToResource, maxTimeMs, timer);
            totalEvaluatedNodes += expanded;

            if (bestPath.Count == 0)
            {
                // Fallback: fire the first admissible non-prohibited controllable event.
                var fallback = admissibleControllables.FirstOrDefault(e => !IsProhibited(e)) ?? admissibleControllables[0];
                ApplyEvent(fallback, 0, ref state, ref scheduler, ref restriction, ref totalObjectiveCost,
                    sequence, tryStep, getActiveTasks, energyProfile, resourceMap);
                continue;
            }

            // 4. Execute up to ControlHorizon (Nc) controllable events from the optimal horizon sequence.
            int controllablesApplied = 0;
            for (int stepIdx = 0; stepIdx < bestPath.Count; stepIdx++)
            {
                var ev = bestPath[stepIdx];
                ApplyEvent(ev, stepIdx, ref state, ref scheduler, ref restriction, ref totalObjectiveCost,
                    sequence, tryStep, getActiveTasks, energyProfile, resourceMap);

                if (ev.IsControllable)
                {
                    controllablesApplied++;
                    if (controllablesApplied >= _config.ControlHorizon)
                        break;
                }

                if (restriction.IsEmpty && EqualityComparer<TState>.Default.Equals(state, targetState))
                    break;
            }
        }

        return (sequence.ToArray(), replanSteps, totalEvaluatedNodes, totalObjectiveCost);
    }

    private (List<AbstractEvent> Path, long ExpandedNodes) SearchHorizon<TState>(
        TState rootState,
        TState targetState,
        Scheduler rootScheduler,
        Restriction rootRestriction,
        int globalStepIndex,
        Func<TState, IEnumerable<AbstractEvent>> getEnabled,
        Func<TState, AbstractEvent, TState?> tryStep,
        Func<TState, int> getActiveTasks,
        EnergyProfile? energyProfile,
        ResourceMap? resourceMap,
        Dictionary<AbstractEvent, float> durationByStart,
            Dictionary<AbstractEvent, string> eventToResource,
        int? maxTimeMs,
        Stopwatch timer)
        where TState : notnull
    {
        var root = new HorizonNode<TState>(
            rootState,
            rootScheduler,
            rootRestriction,
            0.0,
            new List<AbstractEvent>(),
            EstimateRemainingLowerBound(rootRestriction, rootScheduler, durationByStart, eventToResource));

        var frontier = new List<HorizonNode<TState>> { root };
        HorizonNode<TState>? bestGoal = null;
        HorizonNode<TState>? bestPartial = null;
        long expanded = 0;

        for (int depth = 0; depth < _config.PredictionHorizon; depth++)
        {
            if (frontier.Count == 0)
                break;

            if (maxTimeMs.HasValue && timer.ElapsedMilliseconds > maxTimeMs.Value)
                break;

            var nextLayer = new Dictionary<(TState State, int RestHash, int ClockHash), HorizonNode<TState>>();

            foreach (var node in frontier)
            {
                if (expanded >= _config.MaxExpandedNodesPerStep)
                    break;

                if (node.Restriction.IsEmpty && EqualityComparer<TState>.Default.Equals(node.State, targetState))
                {
                    if (bestGoal is null || node.CumulativeCost < bestGoal.CumulativeCost)
                        bestGoal = node;
                    continue;
                }

                var candidates = SelectAdmissibleCandidates(node.State, node.Scheduler, node.Restriction, getEnabled);
                foreach (var ev in candidates)
                {
                    var nextState = tryStep(node.State, ev);
                    if (nextState is null)
                        continue;

                    expanded++;
                    var nextScheduler = node.Scheduler.Update(ev);
                    var nextRestriction = node.Restriction.CanFire(ev) ? node.Restriction.Update(ev) : node.Restriction;
                    double dt = Math.Max(0.0, nextScheduler.ElapsedTime - node.Scheduler.ElapsedTime);
                    double dEnergy = EstimateStepEnergy(ev, dt, getActiveTasks(node.State), energyProfile, resourceMap);

                    var stepCtx = new MpscTransitionContext(
                        ev,
                        node.Scheduler.ElapsedTime,
                        nextScheduler.ElapsedTime,
                        dt,
                        dEnergy,
                        depth,
                        _config.PredictionHorizon,
                        globalStepIndex,
                        nextRestriction.TotalRemaining,
                        getActiveTasks(nextState),
                        _config);

                    double nextCost = node.CumulativeCost + _costModel.EvaluateStepCost(stepCtx);
                    bool isGoal = nextRestriction.IsEmpty && EqualityComparer<TState>.Default.Equals(nextState, targetState);
                    double remLb = isGoal ? 0.0 : EstimateRemainingLowerBound(nextRestriction, nextScheduler, durationByStart, eventToResource);

                    var termCtx = new MpscTerminalContext(
                        nextScheduler.ElapsedTime,
                        nextRestriction.TotalRemaining,
                        remLb,
                        getActiveTasks(nextState),
                        isGoal,
                        _config);
                    double fScore = nextCost + _costModel.EvaluateTerminalCost(termCtx);

                    var nextPath = new List<AbstractEvent>(node.Path.Count + 1);
                    nextPath.AddRange(node.Path);
                    nextPath.Add(ev);

                    var child = new HorizonNode<TState>(nextState, nextScheduler, nextRestriction, nextCost, nextPath, fScore);

                    if (isGoal)
                    {
                        if (bestGoal is null || child.CumulativeCost < bestGoal.CumulativeCost)
                            bestGoal = child;
                        continue;
                    }

                    var key = (nextState, nextRestriction.GetRestrictionHash(), nextScheduler.GetClockHash());
                    if (!nextLayer.TryGetValue(key, out var existing) || child.TotalScore < existing.TotalScore)
                        nextLayer[key] = child;
                }
            }

            if (bestGoal is not null && depth >= _config.ControlHorizon - 1)
                break;

            if (nextLayer.Count == 0)
                break;

            frontier = nextLayer.Values
                .OrderBy(n => n.TotalScore)
                .ThenBy(n => n.Restriction.TotalRemaining)
                .ThenBy(n => n.Scheduler.ElapsedTime)
                .Take(_config.BeamWidth)
                .ToList();

            bestPartial = frontier[0];
        }

        var winner = bestGoal ?? bestPartial;
        return (winner?.Path ?? new List<AbstractEvent>(), expanded);
    }

    private List<AbstractEvent> SelectAdmissibleCandidates<TState>(
        TState state,
        Scheduler scheduler,
        Restriction restriction,
        Func<TState, IEnumerable<AbstractEvent>> getEnabled)
    {
        var enabled = getEnabled(state).ToList();

        // Due uncontrollable events (clock == 0) must fire immediately.
        var dueUncontrollable = enabled.FirstOrDefault(e => !e.IsControllable && scheduler[e] == 0f);
        if (dueUncontrollable is not null)
            return [dueUncontrollable];

        var candidates = new List<AbstractEvent>();

        // Controllable events permitted by both supervisor and remaining batch restriction.
        var controllables = enabled.Where(e => e.IsControllable && restriction.CanFire(e)).ToList();
        var allowedControllables = controllables.Where(e => !IsProhibited(e)).ToList();
        if (allowedControllables.Count > 0)
            candidates.AddRange(allowedControllables);
        else
            candidates.AddRange(controllables);

        // Also allow waiting for the next active uncontrollable completion (enables optimal timing/parallelism).
        var nextUncontrollable = enabled
            .Where(e => !e.IsControllable && !float.IsPositiveInfinity(scheduler[e]))
            .OrderBy(e => scheduler[e])
            .FirstOrDefault();

        if (nextUncontrollable is not null)
            candidates.Add(nextUncontrollable);

        return candidates;
    }

    private void ApplyEvent<TState>(
        AbstractEvent ev,
        int horizonStep,
        ref TState state,
        ref Scheduler scheduler,
        ref Restriction restriction,
        ref double totalObjectiveCost,
        List<AbstractEvent> sequence,
        Func<TState, AbstractEvent, TState?> tryStep,
        Func<TState, int> getActiveTasks,
        EnergyProfile? energyProfile,
        ResourceMap? resourceMap)
        where TState : notnull
    {
        var nextState = tryStep(state, ev)
            ?? throw new InvalidOperationException($"Event '{ev}' is not admissible at current supervisor state.");

        var nextScheduler = scheduler.Update(ev);
        var nextRestriction = restriction.CanFire(ev) ? restriction.Update(ev) : restriction;
        double dt = Math.Max(0.0, nextScheduler.ElapsedTime - scheduler.ElapsedTime);
        double dEnergy = EstimateStepEnergy(ev, dt, getActiveTasks(state), energyProfile, resourceMap);

        var ctx = new MpscTransitionContext(
            ev,
            scheduler.ElapsedTime,
            nextScheduler.ElapsedTime,
            dt,
            dEnergy,
            horizonStep,
            _config.PredictionHorizon,
            sequence.Count,
            nextRestriction.TotalRemaining,
            getActiveTasks(nextState),
            _config);

        totalObjectiveCost += _costModel.EvaluateStepCost(ctx);

        state = nextState;
        scheduler = nextScheduler;
        restriction = nextRestriction;
        sequence.Add(ev);
    }

    private bool IsProhibited(AbstractEvent ev) =>
        _config.ProhibitedEvents is { Count: > 0 } && _config.ProhibitedEvents.Contains(ev);

    private static double EstimateStepEnergy(
        AbstractEvent ev,
        double dt,
        int activeTasks,
        EnergyProfile? profile,
        ResourceMap? resourceMap)
    {
        if (profile is null)
            return 0.0;

        IEnumerable<string>? activeResources = resourceMap is not null
            ? resourceMap.ByStartEvent[ev].Select(op => op.ResourceName)
            : null;
        return profile.ComputeStepEnergy(ev, dt, activeTasks, activeResources);
    }

    private static Dictionary<AbstractEvent, float> BuildDurationLookup(Scheduler scheduler)
    {
        var lookup = new Dictionary<AbstractEvent, float>();
        foreach (var (start, rules) in scheduler.TimeTable)
        {
            float maxDt = 0f;
            foreach (var (_, dt) in rules)
                if (dt > maxDt) maxDt = dt;
            lookup[start] = maxDt;
        }
        return lookup;
    }

    private static Dictionary<AbstractEvent, string> BuildEventToResourceLookup(ResourceMap? resourceMap)
    {
        var map = new Dictionary<AbstractEvent, string>();
        if (resourceMap is null)
            return map;
        foreach (var op in resourceMap.Operations)
        {
            map.TryAdd(op.StartEvent, op.ResourceName);
            map.TryAdd(op.EndEvent, op.ResourceName);
        }
        return map;
    }

    private static double EstimateRemainingLowerBound(
        Restriction restriction,
        Scheduler scheduler,
        Dictionary<AbstractEvent, float> durationByStart,
        Dictionary<AbstractEvent, string> eventToResource)
    {
        // Compute per-resource critical path: active clock on resource + remaining queued duration on that resource.
        var resourceWork = new Dictionary<string, double>();
        double maxActiveClock = 0.0;

        foreach (var (ev, rem) in scheduler.ActiveClocks)
        {
            if (ev.IsControllable || float.IsPositiveInfinity(rem))
                continue;
            if (rem > maxActiveClock)
                maxActiveClock = rem;
            if (eventToResource.TryGetValue(ev, out var res))
                resourceWork[res] = resourceWork.TryGetValue(res, out var cur) ? Math.Max(cur, rem) : rem;
        }

        double maxSingleEventWork = 0.0;
        double totalWork = 0.0;

        foreach (var (ev, count) in restriction.Counts)
        {
            if (count == 0 || !ev.IsControllable)
                continue;
            float dur = durationByStart.TryGetValue(ev, out var d) ? d : 1f;
            double w = dur * count;
            totalWork += w;
            if (w > maxSingleEventWork)
                maxSingleEventWork = w;

            if (eventToResource.TryGetValue(ev, out var res))
                resourceWork[res] = resourceWork.TryGetValue(res, out var cur) ? cur + w : w;
        }

        double maxResourcePath = 0.0;
        foreach (var w in resourceWork.Values)
            if (w > maxResourcePath) maxResourcePath = w;

        int resCount = Math.Max(1, resourceWork.Count);
        double avgResourceLoad = totalWork / resCount;
        return Math.Max(maxActiveClock, Math.Max(maxResourcePath, Math.Max(maxSingleEventWork, avgResourceLoad)));
    }

    private Dictionary<string, object> BuildMetadata(
        int replanSteps,
        long evaluatedNodes,
        double objectiveCost,
        bool usedModular) => new()
        {
            ["PredictionHorizon"] = _config.PredictionHorizon,
            ["ControlHorizon"] = _config.ControlHorizon,
            ["BeamWidth"] = _config.BeamWidth,
            ["ReplanSteps"] = replanSteps,
            ["TotalEvaluatedNodes"] = evaluatedNodes,
            ["ObjectiveCost"] = Math.Round(objectiveCost, 4),
            ["UsedModularSupervisors"] = usedModular
        };

    private sealed record HorizonNode<TState>(
        TState State,
        Scheduler Scheduler,
        Restriction Restriction,
        double CumulativeCost,
        List<AbstractEvent> Path,
        double TotalScore);
}
