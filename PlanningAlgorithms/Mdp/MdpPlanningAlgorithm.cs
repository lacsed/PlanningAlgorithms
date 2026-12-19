using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Choice of bootstrap value for a nonterminal transition.</summary>
public enum TdAlgorithmKind
{
    /// <summary>Maximum enabled action value.</summary>
    QLearning,
    /// <summary>Value of the next action actually taken.</summary>
    Sarsa,
    /// <summary>Expected value under the current behavior policy.</summary>
    ExpectedSarsa
}

/// <summary>Parameters for tabular temporal-difference planning.</summary>
public sealed class MdpConfig(TdAlgorithmKind Algorithm = TdAlgorithmKind.QLearning, int Episodes = 400,
    double Alpha = 0.25, double Gamma = 1.0, ExplorationPolicyKind Exploration = ExplorationPolicyKind.EpsilonGreedy,
    double InitialEpsilon = 0.35, double MinEpsilon = 0.02, double EpsilonDecay = 0.99,
    double SoftmaxTemperature = 2.0, double EnergyWeight = 0.0, double GoalBonus = 0.0,
    double DeadlockPenalty = 10_000.0, bool PreferModularSupervisors = true, double? DiscountFactor = null)
{
    /// <summary>TD update rule.</summary>
    public TdAlgorithmKind Algorithm { get; init; } = Algorithm;
    /// <summary>Training episodes before greedy extraction. Zero permits a rollout without training.</summary>
    public int Episodes { get; init; } = Episodes;
    /// <summary>Initial learning rate.</summary>
    public double Alpha { get; init; } = Alpha;
    /// <summary>Discount factor. The optional DiscountFactor argument takes precedence over Gamma.</summary>
    public double Gamma { get; init; } = DiscountFactor ?? Gamma;
    /// <summary>Alias for Gamma; one gives an undiscounted return.</summary>
    public double DiscountFactor { get => Gamma; init => Gamma = value; }
    /// <summary>Behavior policy used during training.</summary>
    public ExplorationPolicyKind Exploration { get; init; } = Exploration;
    /// <summary>Initial probability of uniform exploration.</summary>
    public double InitialEpsilon { get; init; } = InitialEpsilon;
    /// <summary>Lower bound for the exploration probability.</summary>
    public double MinEpsilon { get; init; } = MinEpsilon;
    /// <summary>Per-episode multiplier for epsilon above its floor or for Boltzmann temperature.</summary>
    public double EpsilonDecay { get; init; } = EpsilonDecay;
    /// <summary>Initial Boltzmann temperature.</summary>
    public double SoftmaxTemperature { get; init; } = SoftmaxTemperature;
    /// <summary>Time-equivalent cost per unit of energy.</summary>
    public double EnergyWeight { get; init; } = EnergyWeight;
    /// <summary>Additional reward for completing the batch at the marked target.</summary>
    public double GoalBonus { get; init; } = GoalBonus;
    /// <summary>Amount subtracted on deadlock or exhaustion of the episode horizon.</summary>
    public double DeadlockPenalty { get; init; } = DeadlockPenalty;
    /// <summary>Use local synchronization when the problem supports it.</summary>
    public bool PreferModularSupervisors { get; init; } = PreferModularSupervisors;
}

/// <summary>Learns a tabular event policy and retains the best completed nominal schedule.</summary>
/// <remarks>Schedules are ranked by makespan plus weighted energy. Training and greedy makespans in
/// metadata are positive infinity when the respective policy did not complete the order.</remarks>
public class MdpPlanningAlgorithm : IPlanningAlgorithm
{
    private readonly MdpConfig _config;
    private readonly TdAlgorithmKind _algorithm;
    private readonly ExplorationPolicy _policy;

    /// <summary>The greedy policy from the last completed search, or null before training.</summary>
    public TrainedSctPolicy? LastTrainedPolicy { get; private set; }

    /// <summary>Creates a planner with a fresh Q-table for each solve.</summary>
    public MdpPlanningAlgorithm(MdpConfig? config = null) : this(config, config?.Algorithm ?? TdAlgorithmKind.QLearning) { }

    private protected MdpPlanningAlgorithm(MdpConfig? config, TdAlgorithmKind algorithm)
    {
        _config = config ?? new();
        _algorithm = algorithm;
        if (!Enum.IsDefined(algorithm)) throw new ArgumentOutOfRangeException(nameof(algorithm));
        ArgumentOutOfRangeException.ThrowIfNegative(_config.Episodes);
        if (_config.Alpha is not (>= 0 and <= 1) || _config.Gamma is not (>= 0 and <= 1))
            throw new ArgumentOutOfRangeException(nameof(config), "Alpha and Gamma must lie in [0, 1].");
        _policy = new(_config.Exploration, _config.InitialEpsilon, _config.MinEpsilon,
            _config.EpsilonDecay, _config.SoftmaxTemperature);
    }

    /// <inheritdoc/>
    public string Name => _algorithm switch
    {
        TdAlgorithmKind.QLearning => "Q-Learning",
        TdAlgorithmKind.Sarsa => "SARSA",
        _ => "Expected SARSA"
    };

    /// <inheritdoc/>
    public string Description => $"{Name} on timed supervisor transitions with batch and energy costs.";

    /// <inheritdoc/>
    public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        if (_config.PreferModularSupervisors && problem is IModularSchedulingProblem modular)
            return SolveModular(modular, options);

        options ??= new();
        var environment = new SctMdpEnvironment(problem, options, _config);
        var run = Search(environment, options, false, events => SequenceValidator.Validate(problem, events,
            batchRestriction: environment.InitialRestriction, checkTiming: true).IsValid);
        return PlanningHelper.BuildResult(Name, problem, run.Sequence, run.ElapsedMs, run.Nodes, options,
            run.Metadata, environment.InitialRestriction);
    }

    /// <summary>Trains, replays and validates exclusively through the local supervisor interface.</summary>
    public PlanningResult SolveModular(IModularSchedulingProblem problem, PlanningOptions? options = null)
    {
        options ??= new();
        var environment = SctMdpEnvironment.ForModular(problem, options, _config);
        var run = Search(environment, options, true, events => SequenceValidator.ValidateModular(problem, events,
            batchRestriction: environment.InitialRestriction, checkTiming: true).IsValid);
        var trace = TimedSequenceSimulator.SimulateModular(problem, run.Sequence, energyProfile: options.EnergyProfile,
            durationModel: options.DurationModel, rng: new Random(options.Seed));
        var events = trace.Steps.Select(step => step.Event).ToArray();
        var validation = options.ValidateResult
            ? SequenceValidator.ValidateModular(problem, events, batchRestriction: environment.InitialRestriction,
                checkTiming: options.DurationModel is null or DeterministicDurationModel)
            : null;
        var metrics = ScheduleMetricsCalculator.Compute(Name, trace, validation, run.ElapsedMs);
        return new(Name, events, trace.Makespan, trace.TotalEnergy, run.ElapsedMs, run.Nodes,
            metrics, validation, trace, run.Metadata);
    }

    private sealed record SearchResult(AbstractEvent[] Sequence, double ElapsedMs, long Nodes,
        IReadOnlyDictionary<string, object> Metadata);

    private sealed record Schedule(AbstractEvent[] Sequence, float Makespan, double Cost);

    private sealed class ActionValues(IReadOnlyList<AbstractEvent> actions)
    {
        // Optimism encourages exploration, but an unfinished path is not evidence of a free completion.
        public Dictionary<AbstractEvent, double> Estimates { get; } = actions.ToDictionary(a => a, _ => 0.0);
        public Dictionary<AbstractEvent, double> Returns { get; } = new();

        public double BackedValue(AbstractEvent action) => Returns.GetValueOrDefault(action, double.NegativeInfinity);

        public Dictionary<AbstractEvent, double> ForDeployment()
        {
            if (Returns.Count == 0) return Estimates;
            foreach (var action in Estimates.Keys)
                Returns.TryAdd(action, double.NegativeInfinity);
            return Returns;
        }
    }

    private readonly record struct Transition(ActionValues Row, AbstractEvent Action, double Reward);

    // In a deterministic environment a better completed suffix can also improve a different prefix
    // reaching the same timed state. Replay those improvements without bootstrapping from unseen actions.
    private void Replay(List<Transition> trajectory)
    {
        double continuation = 0;
        for (int i = trajectory.Count - 1; i >= 0; i--)
        {
            var (row, action, reward) = trajectory[i];
            double target = reward + _config.Gamma * continuation;
            if (target > row.BackedValue(action))
            {
                row.Returns[action] = target;
                row.Estimates[action] = target;
            }
            continuation = row.Returns.Values.Max();
        }
    }

    private SearchResult Search(SctMdpEnvironment environment, PlanningOptions options, bool modular,
        Func<AbstractEvent[], bool> validate)
    {
        var timer = Stopwatch.StartNew();
        var rng = new Random(options.Seed);
        var table = new Dictionary<MdpStateKey, ActionValues>();
        var trajectory = new List<Transition>();
        var path = new List<AbstractEvent>();
        long nodes = 0;
        int episodes = 0, successes = 0;
        Schedule? best = null;

        bool Expired() => options.MaxTimeMs is int limit && timer.ElapsedMilliseconds >= limit;

        ActionValues CurrentRow()
        {
            var key = environment.CurrentStateKey;
            if (!table.TryGetValue(key, out var row)) table[key] = row = new(environment.EnabledActions);
            return row;
        }

        // Alternate optimistic TD sampling with exploration around the best completed suffixes.
        Func<AbstractEvent, double> Behavior(ActionValues row) => episodes % 2 == 1 && row.Returns.Count != 0
            ? row.BackedValue : row.Estimates.GetValueOrDefault;

        Schedule? Rollout(TrainedSctPolicy? greedyPolicy = null)
        {
            environment.Reset();
            trajectory.Clear();
            path.Clear();
            double energy = 0;
            double alpha = _config.Alpha / Math.Sqrt(1 + episodes * _config.Alpha);
            var row = CurrentRow();
            AbstractEvent? pending = null;
            while (!environment.IsTerminal && path.Count < environment.Depth)
            {
                if (greedyPolicy is null && Expired()) return null;
                var action = greedyPolicy?.SelectAction(environment) ?? pending ??
                    _policy.SelectAction(environment.EnabledActions, Behavior(row), episodes, rng);
                var step = environment.Step(action);
                nodes++;
                path.Add(action);
                energy += step.StepEnergy;
                var next = CurrentRow();
                if (greedyPolicy is not null) continue;

                bool timeout = !step.IsTerminal && (path.Count == environment.Depth || Expired());
                double reward = step.Reward - (timeout ? _config.DeadlockPenalty : 0);
                trajectory.Add(new(row, action, reward));
                double continuation = 0;
                if (!step.IsTerminal && !timeout)
                {
                    var enabled = environment.EnabledActions;
                    switch (_algorithm)
                    {
                        case TdAlgorithmKind.QLearning:
                            continuation = next.Estimates.Values.Max();
                            break;
                        case TdAlgorithmKind.Sarsa:
                            // The sample in the target must also be the next behavior action.
                            pending = _policy.SelectAction(enabled, Behavior(next), episodes, rng);
                            continuation = next.Estimates[pending];
                            break;
                        case TdAlgorithmKind.ExpectedSarsa:
                            var probabilities = _policy.GetActionProbabilities(enabled, Behavior(next), episodes);
                            continuation = probabilities.Sum(p => p.Value * next.Estimates[p.Key]);
                            break;
                    }
                }
                double old = row.Estimates[action];
                row.Estimates[action] = old + alpha * (reward + _config.Gamma * continuation - old);
                row = next;
            }

            return environment.ReachedGoal
                ? new(path.ToArray(), environment.ElapsedTime, environment.ElapsedTime + _config.EnergyWeight * energy)
                : null;
        }

        while (episodes < _config.Episodes && !Expired())
        {
            var candidate = Rollout();
            if (candidate is null && Expired()) break;
            episodes++;
            if (candidate is null) continue;
            successes++;
            if (_config.Alpha > 0) Replay(trajectory);
            if (best is null || candidate.Cost < best.Cost) best = candidate;
        }

        if (best is null && Expired()) throw new TimeoutException($"{Name} exceeded its search budget of {options.MaxTimeMs} ms.");
        // Evaluate the exported policy independently of the search budget and the result replay model.
        var policy = new TrainedSctPolicy(table.ToDictionary(p => p.Key, p => p.Value.ForDeployment()), options.Seed);
        var greedy = Rollout(policy);
        if (greedy is not null && !validate(greedy.Sequence)) greedy = null;
        var winner = greedy is not null && (best is null || greedy.Cost <= best.Cost) ? greedy : best;
        var sequence = winner?.Sequence ?? GuidedRollout();
        timer.Stop();
        LastTrainedPolicy = policy;
        var metadata = new Dictionary<string, object>
        {
            ["EpisodesRun"] = episodes,
            ["StatesVisited"] = table.Count,
            ["SuccessfulEpisodes"] = successes,
            ["UsedModularSupervisors"] = modular,
            ["BestTrainingMakespan"] = best?.Makespan ?? float.PositiveInfinity,
            ["BestEpisodeMakespan"] = best?.Makespan ?? double.PositiveInfinity,
            ["GreedyPolicyMakespan"] = greedy?.Makespan ?? double.PositiveInfinity,
            ["GreedyPolicyValid"] = greedy is not null
        };
        return new(sequence, timer.Elapsed.TotalMilliseconds, nodes, metadata);

        // Backtrack in descending Q order when neither learned rollout completed the order.
        // Keep only branches on the current path and discard repeated, no-shorter prefixes.
        AbstractEvent[] GuidedRollout()
        {
            environment.Reset();
            path.Clear();
            var seen = new Dictionary<MdpStateKey, int>();
            var stack = new Stack<(SctMdpEnvironment State, AbstractEvent Action, int Depth)>();
            var current = environment;
            while (!current.ReachedGoal)
            {
                if (Expired()) throw new TimeoutException($"{Name} exceeded its search budget of {options.MaxTimeMs} ms.");
                var key = current.CurrentStateKey;
                if (path.Count < current.Depth && (!seen.TryGetValue(key, out int depth) || path.Count < depth))
                {
                    seen[key] = path.Count;
                    var row = table.GetValueOrDefault(key)?.Estimates;
                    foreach (var action in current.EnabledActions.OrderBy(a => row?.GetValueOrDefault(a) ?? 0))
                        stack.Push((current, action, path.Count));
                }
                if (!stack.TryPop(out var branch))
                    throw new InvalidOperationException($"{Name} could not complete the order in {environment.Depth} events.");
                path.RemoveRange(branch.Depth, path.Count - branch.Depth);
                path.Add(branch.Action);
                current = branch.State.Fork();
                current.Step(branch.Action);
                nodes++;
            }
            return path.ToArray();
        }
    }
}

/// <summary>Off-policy Q-learning with a maximum-value bootstrap.</summary>
public sealed class QLearningAlgorithm(MdpConfig? config = null)
    : MdpPlanningAlgorithm(config, TdAlgorithmKind.QLearning);

/// <summary>On-policy SARSA with a sampled next action.</summary>
public sealed class SarsaAlgorithm(MdpConfig? config = null)
    : MdpPlanningAlgorithm(config, TdAlgorithmKind.Sarsa);

/// <summary>On-policy Expected SARSA with an exact expectation over enabled actions.</summary>
public sealed class ExpectedSarsaAlgorithm(MdpConfig? config = null)
    : MdpPlanningAlgorithm(config, TdAlgorithmKind.ExpectedSarsa);
