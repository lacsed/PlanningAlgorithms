using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Tests;

[Collection(nameof(BenchmarkProblems))]
public sealed class MdpPlanningTests(BenchmarkProblems problems)
{
    private const int Episodes = 16;

    [Fact]
    public void DefaultReturnIsUndiscounted() => Assert.Equal(1d, new MdpConfig().DiscountFactor);

    private static MdpPlanningAlgorithm CreatePlanner(TdAlgorithmKind algorithm,
        ExplorationPolicyKind exploration = ExplorationPolicyKind.EpsilonGreedy, int episodes = Episodes)
    {
        // Solve would otherwise use the local supervisors on all four benchmarks.
        var config = new MdpConfig(Episodes: episodes, Exploration: exploration, PreferModularSupervisors: false);
        return algorithm switch
        {
            TdAlgorithmKind.QLearning => new QLearningAlgorithm(config),
            TdAlgorithmKind.Sarsa => new SarsaAlgorithm(config),
            TdAlgorithmKind.ExpectedSarsa => new ExpectedSarsaAlgorithm(config),
            _ => throw new ArgumentOutOfRangeException(nameof(algorithm))
        };
    }

    private static double AssertGreedyMetrics(PlanningResult result)
    {
        Assert.NotNull(result.Metadata);
        var best = Assert.IsType<double>(result.Metadata["BestEpisodeMakespan"]);
        var greedy = Assert.IsType<double>(result.Metadata["GreedyPolicyMakespan"]);
        Assert.True(Assert.IsType<bool>(result.Metadata["GreedyPolicyValid"]));
        Assert.True(double.IsFinite(best) && best > 0);
        Assert.True(double.IsFinite(greedy) && greedy > 0);
        Assert.Equal(Math.Min(best, greedy), result.Makespan);
        return greedy;
    }

    public static TheoryData<TdAlgorithmKind, ExplorationPolicyKind, int> SmallFactoryCases()
    {
        var cases = new TheoryData<TdAlgorithmKind, ExplorationPolicyKind, int>();
        foreach (var algorithm in Enum.GetValues<TdAlgorithmKind>())
        foreach (var policy in Enum.GetValues<ExplorationPolicyKind>())
        foreach (int batch in new[] { 1, 2 })
            cases.Add(algorithm, policy, batch);
        return cases;
    }

    [Theory]
    [MemberData(nameof(SmallFactoryCases))]
    public void LearnsValidSmallFactorySchedule(TdAlgorithmKind algorithm, ExplorationPolicyKind policy, int batch)
    {
        var problem = problems.Get(Benchmark.SmallFactory);
        var result = CreatePlanner(algorithm, policy).Solve(problem, new() { Products = batch, Seed = 42 });

        Assert.NotNull(result.Metadata);
        Assert.False(Assert.IsType<bool>(result.Metadata["UsedModularSupervisors"]));
        Assert.Equal(Episodes, result.Metadata["EpisodesRun"]);
        Assert.True(Assert.IsType<int>(result.Metadata["SuccessfulEpisodes"]) > 0);
        AssertGreedyMetrics(result);
        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
    }

    [Theory]
    [InlineData(TdAlgorithmKind.QLearning)]
    [InlineData(TdAlgorithmKind.Sarsa)]
    [InlineData(TdAlgorithmKind.ExpectedSarsa)]
    public void ExplicitModularPlanningUsesLocalSupervisors(TdAlgorithmKind algorithm)
    {
        var problem = Assert.IsAssignableFrom<IModularSchedulingProblem>(problems.Get(Benchmark.SmallFactory));
        var result = CreatePlanner(algorithm).SolveModular(problem, new() { Products = 1, Seed = 42 });

        Assert.NotNull(result.Metadata);
        Assert.True(Assert.IsType<bool>(result.Metadata["UsedModularSupervisors"]));
        AssertGreedyMetrics(result);
        var validation = SequenceValidator.ValidateModular(problem, result.Sequence, products: 1, checkTiming: true);
        Assert.True(validation.IsValid, string.Join(Environment.NewLine, validation.Violations));
    }

    [Theory]
    [InlineData(TdAlgorithmKind.QLearning, false)]
    [InlineData(TdAlgorithmKind.Sarsa, false)]
    [InlineData(TdAlgorithmKind.ExpectedSarsa, false)]
    [InlineData(TdAlgorithmKind.QLearning, true)]
    [InlineData(TdAlgorithmKind.Sarsa, true)]
    [InlineData(TdAlgorithmKind.ExpectedSarsa, true)]
    public void OnlineGreedyPolicyCompletesFmsCompetitively(TdAlgorithmKind algorithm, bool modular)
    {
        var problem = problems.Get(Benchmark.Fms);
        var local = Assert.IsAssignableFrom<IModularSchedulingProblem>(problem);
        var options = new PlanningOptions { Products = 1, Seed = 42 };
        var planner = CreatePlanner(algorithm, episodes: 64);
        Assert.Null(planner.LastTrainedPolicy);
        var result = modular ? planner.SolveModular(local, options) : planner.Solve(problem, options);
        Assert.Equal(modular, result.Metadata!["UsedModularSupervisors"]);
        Assert.True(result.Validation?.IsValid);
        var greedy = AssertGreedyMetrics(result);
        Assert.True(greedy <= 245, $"Greedy policy took {greedy} time units.");

        // Replay the exported policy in a fresh environment, not the winning episode's sequence.
        var policy = Assert.IsType<TrainedSctPolicy>(planner.LastTrainedPolicy);
        var env = modular ? SctMdpEnvironment.ForModular(local, options) : new SctMdpEnvironment(problem, options);
        var sequence = new List<AbstractEvent>();
        while (!env.IsTerminal && sequence.Count < env.Depth)
        {
            var key = env.CurrentStateKey.ToString();
            var enabled = env.EnabledActions;
            var action = policy.SelectAction(env);
            Assert.Contains(action, enabled);
            Assert.Equal(action, policy.SelectAction(key, enabled));
            var value = policy.GetActionValue(key, action);
            Assert.Equal(enabled.Max(e => policy.GetActionValue(key, e)), value);
            if (sequence.Count == 0) Assert.True(value < 0 && double.IsFinite(value));
            env.Step(action);
            sequence.Add(action);
        }

        Assert.True(env.ReachedGoal);
        Assert.Equal(greedy, env.ElapsedTime);
        var validation = modular
            ? SequenceValidator.ValidateModular(local, sequence, products: 1, checkTiming: true)
            : SequenceValidator.Validate(problem, sequence, products: 1, checkTiming: true);
        Assert.True(validation.IsValid, string.Join(Environment.NewLine, validation.Violations));
    }

    [Theory]
    [InlineData(Benchmark.EzpeletaFms)]
    [InlineData(Benchmark.Blocking2x2)]
    public void QLearningCompletesOneBatchOnSharedResources(Benchmark benchmark)
    {
        var problem = problems.Get(benchmark);
        var result = CreatePlanner(TdAlgorithmKind.QLearning).Solve(problem, new() { Products = 1, Seed = 42 });

        BenchmarkProblems.AssertValid(problem, result.Sequence, 1);
    }
}
