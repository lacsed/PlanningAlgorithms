using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Decentralized;

/// <summary>
/// Decentralized Adaptive Coordination combining Supervisor Localization, local MDPs,
/// and Stochastic Consensus (M. P. Loures, PPGEE/UFMG, 2026, Chapter 5, Algorithm 2).
/// </summary>
/// <remarks>
/// Each localized/modular supervisor (or subsystem resource partition) operates as a local MDP agent
/// maintaining local Q-values over its localized state view. At every decision step, agents synchronize
/// their event-occurrence beliefs via synchronous stochastic consensus (Eqs. 5.13–5.17) and select
/// formally admissible events strictly enforced by the supervisor.
/// </remarks>
public sealed class DecentralizedConsensusMdpAlgorithm : IPlanningAlgorithm
{
    private readonly DecentralizedConsensusConfig _config;

    /// <summary>Creates a decentralized consensus MDP planner.</summary>
    public DecentralizedConsensusMdpAlgorithm(DecentralizedConsensusConfig? config = null)
    {
        _config = config ?? new DecentralizedConsensusConfig();
        _config.Validate();
    }

    /// <inheritdoc/>
    public string Name => "Decentralized-Consensus-MDP";

    /// <inheritdoc/>
    public string Description =>
        $"Decentralized Supervisor Localization + Local MDPs + Stochastic Consensus " +
        $"(episodes={_config.Episodes}, zeta={_config.ConsensusMixingParameter:0.##}, eta={_config.LocalBlendParameter:0.##}).";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        options ??= new PlanningOptions();

        bool useModular = (_config.UseModularSupervisors || options.UseModularSupervisors)
            && problem is IModularSchedulingProblem;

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

        int seed = options.Seed != 42 || _config.Seed == 42 ? options.Seed : _config.Seed;
        var rng = new Random(seed);
        var timer = Stopwatch.StartNew();

        if (useModular && problem is IModularSchedulingProblem modular)
        {
            var agentAlphabets = BuildModularAgentAlphabets(modular);
            var outcome = RunDecentralizedCoordination(
                modular.InitialModularState,
                modular.TargetModularState,
                modular.InitialScheduler,
                restriction,
                maxDepth,
                agentAlphabets,
                s => modular.GetEnabledEvents(s),
                (s, e) => modular.TryTransition(s, e, out var next) ? next : null,
                (s, agentIdx) => GetModularLocalStateKey(s, agentIdx),
                rng,
                options.MaxTimeMs,
                timer);

            timer.Stop();

            // Prefer the greedy consensus policy when valid, otherwise fall back to best explored trajectory.
            var chosenSequence = outcome.GreedyValid && outcome.GreedySequence.Length > 0
                ? outcome.GreedySequence
                : outcome.BestSequence;

            var metadata = BuildMetadata(agentAlphabets.Count, outcome, usedModular: true);
            var trace = TimedSequenceSimulator.SimulateModular(modular, chosenSequence, energyProfile: options.EnergyProfile,
                durationModel: options.DurationModel, rng: new Random(seed), autoCompleteUncontrollables: false);
            var events = trace.Steps.Select(step => step.Event).ToArray();
            var validation = options.ValidateResult
                ? SequenceValidator.ValidateModular(modular, events, batchRestriction: restriction,
                    checkTiming: options.DurationModel is null or DeterministicDurationModel)
                : null;
            var metrics = ScheduleMetricsCalculator.Compute(Name, trace, validation, timer.Elapsed.TotalMilliseconds);
            return new PlanningResult(Name, events, trace.Makespan, trace.TotalEnergy, timer.Elapsed.TotalMilliseconds,
                outcome.NodesExplored, metrics, validation, trace, metadata);
        }
        else
        {
            var transitions = problem.Transitions;
            var agentAlphabets = BuildMonolithicAgentAlphabets(problem);
            var outcome = RunDecentralizedCoordination(
                problem.InitialState,
                problem.TargetState,
                problem.InitialScheduler,
                restriction,
                maxDepth,
                agentAlphabets,
                s => transitions.TryGetValue(s, out var map) ? map.Keys : Array.Empty<AbstractEvent>(),
                (s, e) => transitions.TryGetValue(s, out var map) && map.TryGetValue(e, out var next) ? next : null,
                (s, agentIdx) => HashCode.Combine(s, agentIdx),
                rng,
                options.MaxTimeMs,
                timer);

            timer.Stop();

            var chosenSequence = outcome.GreedyValid && outcome.GreedySequence.Length > 0
                ? outcome.GreedySequence
                : outcome.BestSequence;

            var metadata = BuildMetadata(agentAlphabets.Count, outcome, usedModular: false);
            return PlanningHelper.BuildResult(Name, problem, chosenSequence, timer.Elapsed.TotalMilliseconds,
                outcome.NodesExplored, options, metadata, batchRestriction: restriction, autoCompleteUncontrollables: false);
        }
    }

    private CoordinationOutcome RunDecentralizedCoordination<TState>(
        TState initialState,
        TState targetState,
        Scheduler initialScheduler,
        Restriction initialRestriction,
        int maxDepth,
        List<HashSet<AbstractEvent>> agentAlphabets,
        Func<TState, IEnumerable<AbstractEvent>> getEnabled,
        Func<TState, AbstractEvent, TState?> tryStep,
        Func<TState, int, int> getLocalStateKey,
        Random rng,
        int? maxTimeMs,
        Stopwatch timer)
        where TState : notnull
    {
        int agentCount = agentAlphabets.Count;
        // Each local agent maintains its own Q-table over (localStateHash, remainingBucket) -> action Q-value.
        var localQ = new Dictionary<(int LocalKey, int RemainingHash, AbstractEvent Action), double>[agentCount];
        for (int i = 0; i < agentCount; i++)
            localQ[i] = new Dictionary<(int, int, AbstractEvent), double>();

        var consensus = new StochasticConsensusEngine(
            agentAlphabets,
            _config.ConsensusMixingParameter,
            _config.LocalBlendParameter,
            _config.MaxConsensusIterations,
            _config.ConsensusTolerance);

        AbstractEvent[] bestSequence = Array.Empty<AbstractEvent>();
        float bestMakespan = float.PositiveInfinity;
        List<RecordedStep>? bestTrajectory = null;
        long nodesExplored = 0;
        int safetyLimit = Math.Max(maxDepth * 4 + 32, 128);

        int episodes = _config.Episodes;
        for (int ep = 0; ep < episodes; ep++)
        {
            if (maxTimeMs.HasValue && timer.ElapsedMilliseconds > maxTimeMs.Value && bestSequence.Length > 0)
                break;

            double progress = episodes > 1 ? (double)ep / (episodes - 1) : 1.0;
            double epsilon = _config.InitialEpsilon + (_config.MinEpsilon - _config.InitialEpsilon) * progress;

            var episodeResult = RunEpisode(
                initialState, targetState, initialScheduler, initialRestriction,
                agentCount, localQ, consensus, getEnabled, tryStep, getLocalStateKey,
                epsilon, learn: true, rng, safetyLimit, ref nodesExplored);

            if (episodeResult.ReachedGoal && episodeResult.Makespan < bestMakespan)
            {
                bestMakespan = episodeResult.Makespan;
                bestSequence = episodeResult.Sequence;
                bestTrajectory = episodeResult.Trajectory;
            }

            // Reinforce the best discovered trajectory via reverse TD replay so local policies align.
            if (bestTrajectory is not null && (ep % 5 == 4 || ep == episodes - 1))
                ReplayTrajectoryReverse(bestTrajectory, agentCount, localQ);
        }

        // Final pure greedy evaluation using the learned local MDPs + stochastic consensus (epsilon = 0).
        var greedyEval = RunEpisode(
            initialState, targetState, initialScheduler, initialRestriction,
            agentCount, localQ, consensus, getEnabled, tryStep, getLocalStateKey,
            epsilon: 0.0, learn: false, rng, safetyLimit, ref nodesExplored);

        if (bestSequence.Length == 0 && greedyEval.ReachedGoal)
        {
            bestSequence = greedyEval.Sequence;
            bestMakespan = greedyEval.Makespan;
        }

        return new CoordinationOutcome(
            BestSequence: bestSequence,
            BestEpisodeMakespan: bestMakespan,
            GreedySequence: greedyEval.Sequence,
            GreedyPolicyMakespan: greedyEval.ReachedGoal ? greedyEval.Makespan : float.PositiveInfinity,
            GreedyValid: greedyEval.ReachedGoal,
            NodesExplored: nodesExplored,
            ConsensusRounds: consensus.ConsensusRounds,
            AverageConsensusIterations: consensus.AverageIterations,
            AgreementRate: consensus.AgreementRate);
    }

    private EpisodeResult RunEpisode<TState>(
        TState initialState,
        TState targetState,
        Scheduler initialScheduler,
        Restriction initialRestriction,
        int agentCount,
        Dictionary<(int LocalKey, int RemainingHash, AbstractEvent Action), double>[] localQ,
        StochasticConsensusEngine consensus,
        Func<TState, IEnumerable<AbstractEvent>> getEnabled,
        Func<TState, AbstractEvent, TState?> tryStep,
        Func<TState, int, int> getLocalStateKey,
        double epsilon,
        bool learn,
        Random rng,
        int safetyLimit,
        ref long nodesExplored)
        where TState : notnull
    {
        var state = initialState;
        var scheduler = initialScheduler;
        var restriction = initialRestriction;
        var sequence = new List<AbstractEvent>();
        var trajectory = learn ? new List<RecordedStep>() : null;

        while (!(restriction.IsEmpty && EqualityComparer<TState>.Default.Equals(state, targetState)))
        {
            if (sequence.Count >= safetyLimit)
                return new EpisodeResult(false, float.PositiveInfinity, sequence.ToArray(), trajectory);

            var enabled = getEnabled(state).ToList();
            if (enabled.Count == 0)
                return new EpisodeResult(false, float.PositiveInfinity, sequence.ToArray(), trajectory);

            // 1. Fire any due uncontrollable completion immediately.
            var dueUncontrollable = enabled.FirstOrDefault(e => !e.IsControllable && scheduler[e] == 0f);
            if (dueUncontrollable is not null)
            {
                var nextState = tryStep(state, dueUncontrollable)!;
                scheduler = scheduler.Update(dueUncontrollable);
                if (restriction.CanFire(dueUncontrollable))
                    restriction = restriction.Update(dueUncontrollable);
                state = nextState;
                sequence.Add(dueUncontrollable);
                nodesExplored++;
                continue;
            }

            // 2. Build admissible decision candidates: prioritize admissible controllable starts;
            // advance to next uncontrollable completion when no controllable event is admissible.
            var candidates = enabled.Where(e => e.IsControllable && restriction.CanFire(e)).ToList();
            if (candidates.Count == 0)
            {
                var nextUncontrollable = enabled
                    .Where(e => !e.IsControllable && !float.IsPositiveInfinity(scheduler[e]))
                    .OrderBy(e => scheduler[e])
                    .FirstOrDefault();

                if (nextUncontrollable is not null)
                    candidates.Add(nextUncontrollable);
            }

            if (candidates.Count == 0)
                return new EpisodeResult(false, float.PositiveInfinity, sequence.ToArray(), trajectory);

            int remHash = restriction.GetRestrictionHash();
            var localKeys = new int[agentCount];
            for (int i = 0; i < agentCount; i++)
                localKeys[i] = getLocalStateKey(state, i);

            AbstractEvent chosen;
            if (candidates.Count == 1)
            {
                if (candidates[0].IsControllable)
                    consensus.Synchronize(candidates, Array.Empty<double[]>());
                chosen = candidates[0];
            }
            else
            {
                // Each agent forms its local empirical preference distribution p_tilde_i(k) over admissible actions.
                double unseenDefault = learn ? 0.0 : -1e5;
                var localDistributions = new double[agentCount][];
                for (int i = 0; i < agentCount; i++)
                    localDistributions[i] = ComputeLocalDistribution(localQ[i], localKeys[i], remHash, candidates, scheduler, unseenDefault);

                // Run synchronous stochastic consensus across agents.
                var consensusProbs = consensus.Synchronize(candidates, localDistributions);

                if (learn && rng.NextDouble() < epsilon)
                {
                    chosen = candidates[rng.Next(candidates.Count)];
                }
                else
                {
                    // Pick the admissible action maximizing consensus probability (tie-broken by mean local Q-value).
                    int bestIdx = 0;
                    double bestScore = double.NegativeInfinity;
                    for (int a = 0; a < candidates.Count; a++)
                    {
                        double meanQ = 0.0;
                        for (int i = 0; i < agentCount; i++)
                            meanQ += GetQ(localQ[i], localKeys[i], remHash, candidates[a], unseenDefault);
                        meanQ /= agentCount;

                        double score = consensusProbs[a] + 1e-4 * meanQ;
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestIdx = a;
                        }
                    }
                    chosen = candidates[bestIdx];
                }
            }

            var nextS = tryStep(state, chosen)!;
            var nextSched = scheduler.Update(chosen);
            var nextRest = restriction.CanFire(chosen) ? restriction.Update(chosen) : restriction;
            double dt = Math.Max(0.0, nextSched.ElapsedTime - scheduler.ElapsedTime);
            double reward = -dt;

            nodesExplored++;

            if (learn)
            {
                int nextRemHash = nextRest.GetRestrictionHash();
                var nextLocalKeys = new int[agentCount];
                for (int i = 0; i < agentCount; i++)
                    nextLocalKeys[i] = getLocalStateKey(nextS, i);

                bool isGoal = nextRest.IsEmpty && EqualityComparer<TState>.Default.Equals(nextS, targetState);
                var nextCandidates = isGoal
                    ? Array.Empty<AbstractEvent>()
                    : GetNextDecisionCandidates(nextS, nextSched, nextRest, getEnabled);

                for (int i = 0; i < agentCount; i++)
                {
                    double maxNextQ = isGoal || nextCandidates.Length == 0
                        ? 0.0
                        : nextCandidates.Max(a => GetQ(localQ[i], nextLocalKeys[i], nextRemHash, a));

                    double oldQ = GetQ(localQ[i], localKeys[i], remHash, chosen);
                    double target = reward + _config.DiscountFactor * maxNextQ;
                    localQ[i][(localKeys[i], remHash, chosen)] = oldQ + _config.LearningRate * (target - oldQ);
                }

                trajectory!.Add(new RecordedStep(localKeys, remHash, chosen, reward, nextLocalKeys, nextRemHash, isGoal));
            }

            state = nextS;
            scheduler = nextSched;
            restriction = nextRest;
            sequence.Add(chosen);
        }

        return new EpisodeResult(true, scheduler.ElapsedTime, sequence.ToArray(), trajectory);
    }

    private void ReplayTrajectoryReverse(
        List<RecordedStep> trajectory,
        int agentCount,
        Dictionary<(int LocalKey, int RemainingHash, AbstractEvent Action), double>[] localQ)
    {
        double returnToGo = 0.0;
        for (int t = trajectory.Count - 1; t >= 0; t--)
        {
            var step = trajectory[t];
            returnToGo = step.Reward + _config.DiscountFactor * returnToGo;
            for (int i = 0; i < agentCount; i++)
            {
                var key = (step.LocalKeys[i], step.RemainingHash, step.Action);
                if (localQ[i].TryGetValue(key, out var oldQ))
                    localQ[i][key] = Math.Max(oldQ, returnToGo);
                else
                    localQ[i][key] = returnToGo;
            }
        }
    }

    private double[] ComputeLocalDistribution(
        Dictionary<(int LocalKey, int RemainingHash, AbstractEvent Action), double> qTable,
        int localKey,
        int remHash,
        List<AbstractEvent> candidates,
        Scheduler scheduler,
        double unseenDefault)
    {
        int m = candidates.Count;
        var logits = new double[m];
        double maxLogit = double.NegativeInfinity;
        double invTemp = 1.0 / _config.SoftmaxTemperature;

        for (int a = 0; a < m; a++)
        {
            double q = GetQ(qTable, localKey, remHash, candidates[a], unseenDefault);
            // Mild bias against waiting when a zero-delay controllable action has equal Q-value.
            double delayBias = candidates[a].IsControllable ? 0.0 : -0.05 * Math.Min(10.0, scheduler[candidates[a]]);
            double val = (q + delayBias) * invTemp;
            logits[a] = val;
            if (val > maxLogit)
                maxLogit = val;
        }

        var probs = new double[m];
        double sum = 0.0;
        for (int a = 0; a < m; a++)
        {
            double e = Math.Exp(Math.Clamp(logits[a] - maxLogit, -40.0, 0.0));
            probs[a] = e;
            sum += e;
        }

        if (sum > 1e-12)
        {
            double inv = 1.0 / sum;
            for (int a = 0; a < m; a++)
                probs[a] *= inv;
        }
        else
        {
            double u = 1.0 / m;
            for (int a = 0; a < m; a++)
                probs[a] = u;
        }

        return probs;
    }

    private static AbstractEvent[] GetNextDecisionCandidates<TState>(
        TState state,
        Scheduler scheduler,
        Restriction restriction,
        Func<TState, IEnumerable<AbstractEvent>> getEnabled)
    {
        var enabled = getEnabled(state).ToList();
        var due = enabled.FirstOrDefault(e => !e.IsControllable && scheduler[e] == 0f);
        if (due is not null)
            return [due];

        var list = enabled.Where(e => e.IsControllable && restriction.CanFire(e)).ToList();
        var nextU = enabled
            .Where(e => !e.IsControllable && !float.IsPositiveInfinity(scheduler[e]))
            .OrderBy(e => scheduler[e])
            .FirstOrDefault();
        if (nextU is not null)
            list.Add(nextU);
        return list.ToArray();
    }

    private static double GetQ(
        Dictionary<(int LocalKey, int RemainingHash, AbstractEvent Action), double> qTable,
        int localKey,
        int remHash,
        AbstractEvent action,
        double defaultValue = 0.0) =>
        qTable.TryGetValue((localKey, remHash, action), out var val) ? val : defaultValue;

    private static int GetModularLocalStateKey(ModularState state, int agentIdx)
    {
        var components = state.ComponentStates;
        if (agentIdx >= 0 && agentIdx < components.Length)
            return components[agentIdx].GetHashCode();
        return state.GetHashCode();
    }

    private static List<HashSet<AbstractEvent>> BuildModularAgentAlphabets(IModularSchedulingProblem modular)
    {
        var list = new List<HashSet<AbstractEvent>>();
        foreach (var localSup in modular.LocalSupervisors)
            list.Add(localSup.Events.ToHashSet());

        if (list.Count == 0)
            list.Add(modular.Events.ToHashSet());
        return list;
    }

    private static List<HashSet<AbstractEvent>> BuildMonolithicAgentAlphabets(ISchedulingProblem problem)
    {
        if (problem is IResourceMappedProblem mapped && mapped.ResourceMap.Operations.Count > 0)
        {
            var byResource = mapped.ResourceMap.Operations
                .GroupBy(op => op.ResourceName)
                .Select(g => g.SelectMany(op => new[] { op.StartEvent, op.EndEvent }).ToHashSet())
                .ToList();
            if (byResource.Count > 0)
                return byResource;
        }

        return [problem.Events.ToHashSet()];
    }

    private Dictionary<string, object> BuildMetadata(int localAgents, CoordinationOutcome outcome, bool usedModular) => new()
    {
        ["LocalAgents"] = localAgents,
        ["ConsensusRounds"] = outcome.ConsensusRounds,
        ["AverageConsensusIterations"] = Math.Round(outcome.AverageConsensusIterations, 3),
        ["AgreementRate"] = Math.Round(outcome.AgreementRate, 4),
        ["BestEpisodeMakespan"] = outcome.BestEpisodeMakespan,
        ["GreedyPolicyMakespan"] = outcome.GreedyPolicyMakespan,
        ["GreedyPolicyValid"] = outcome.GreedyValid,
        ["ConsensusMixingZeta"] = _config.ConsensusMixingParameter,
        ["LocalBlendEta"] = _config.LocalBlendParameter,
        ["UsedModularSupervisors"] = usedModular
    };

    private sealed record RecordedStep(
        int[] LocalKeys,
        int RemainingHash,
        AbstractEvent Action,
        double Reward,
        int[] NextLocalKeys,
        int NextRemainingHash,
        bool IsGoal);

    private sealed record EpisodeResult(
        bool ReachedGoal,
        float Makespan,
        AbstractEvent[] Sequence,
        List<RecordedStep>? Trajectory);

    private sealed record CoordinationOutcome(
        AbstractEvent[] BestSequence,
        float BestEpisodeMakespan,
        AbstractEvent[] GreedySequence,
        float GreedyPolicyMakespan,
        bool GreedyValid,
        long NodesExplored,
        long ConsensusRounds,
        double AverageConsensusIterations,
        double AgreementRate);
}
