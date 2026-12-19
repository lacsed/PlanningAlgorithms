using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Simulation;

namespace PlanningAlgorithms.Tests;

[Collection(nameof(BenchmarkProblems))]
public sealed class MdpPlanningTests(BenchmarkProblems problems)
{
    private const int Episodes = 16;

    private static MdpPlanningAlgorithm CreatePlanner(TdAlgorithmKind algorithm,
        ExplorationPolicyKind exploration = ExplorationPolicyKind.EpsilonGreedy)
    {
        // Solve would otherwise use the local supervisors on all four benchmarks.
        var config = new MdpConfig(Episodes: Episodes, Exploration: exploration, PreferModularSupervisors: false);
        return algorithm switch
        {
            TdAlgorithmKind.QLearning => new QLearningAlgorithm(config),
            TdAlgorithmKind.Sarsa => new SarsaAlgorithm(config),
            TdAlgorithmKind.ExpectedSarsa => new ExpectedSarsaAlgorithm(config),
            _ => throw new ArgumentOutOfRangeException(nameof(algorithm))
        };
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
        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
    }

    [Theory]
    [InlineData(TdAlgorithmKind.QLearning, Benchmark.SmallFactory)]
    [InlineData(TdAlgorithmKind.Sarsa, Benchmark.SmallFactory)]
    [InlineData(TdAlgorithmKind.ExpectedSarsa, Benchmark.SmallFactory)]
    [InlineData(TdAlgorithmKind.QLearning, Benchmark.Fms)]
    [InlineData(TdAlgorithmKind.Sarsa, Benchmark.Fms)]
    [InlineData(TdAlgorithmKind.ExpectedSarsa, Benchmark.Fms)]
    public void ExplicitModularPlanningUsesLocalSupervisors(TdAlgorithmKind algorithm, Benchmark benchmark)
    {
        var problem = Assert.IsAssignableFrom<IModularSchedulingProblem>(problems.Get(benchmark));
        var result = CreatePlanner(algorithm).SolveModular(problem, new() { Products = 1, Seed = 42 });

        Assert.NotNull(result.Metadata);
        Assert.True(Assert.IsType<bool>(result.Metadata["UsedModularSupervisors"]));
        var validation = SequenceValidator.ValidateModular(problem, result.Sequence, products: 1, checkTiming: true);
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
