using PlanningAlgorithms.MultiObjective;
using PlanningAlgorithms.Stochastic;
using PlanningDES;

namespace PlanningAlgorithms.Tests;

[Collection(nameof(BenchmarkProblems))]
public sealed class MultiObjectiveAndStochasticTests(BenchmarkProblems problems)
{
    [Theory]
    [InlineData(Benchmark.SmallFactory, 2)]
    [InlineData(Benchmark.Fms, 1)]
    public void ParetoFrontierContainsOnlyValidNondominatedSchedules(Benchmark benchmark, int batch)
    {
        var problem = problems.Get(benchmark);
        var planner = new MultiObjectiveParetoPlanner();
        var result = planner.SolvePareto(problem, new() { Products = batch, Seed = 42 });
        var frontier = result.ParetoFrontier;

        Assert.NotEmpty(frontier);
        Assert.True(result.Hypervolume >= 0);
        Assert.Contains(result.KneeSolution, frontier);
        Assert.Contains(result.MinMakespanSolution, frontier);
        Assert.Contains(result.MinEnergySolution, frontier);
        Assert.Equal(frontier.Min(s => s.Makespan), result.MinMakespanSolution.Makespan);
        Assert.Equal(frontier.Min(s => s.TotalEnergy), result.MinEnergySolution.TotalEnergy);
        foreach (var solution in frontier)
        {
            BenchmarkProblems.AssertValid(problem, solution.Sequence, batch);
            Assert.DoesNotContain(frontier, other =>
                other.Makespan <= solution.Makespan && other.TotalEnergy <= solution.TotalEnergy &&
                (other.Makespan < solution.Makespan || other.TotalEnergy < solution.TotalEnergy));
        }
    }

    public enum Distribution { TruncatedNormal, Uniform }

    public static TheoryData<Benchmark, int, Distribution, RobustnessCriterion> StochasticCases()
    {
        var cases = new TheoryData<Benchmark, int, Distribution, RobustnessCriterion>();
        foreach (var distribution in Enum.GetValues<Distribution>())
        foreach (var criterion in Enum.GetValues<RobustnessCriterion>())
        {
            cases.Add(Benchmark.SmallFactory, 2, distribution, criterion);
            cases.Add(Benchmark.Fms, 1, distribution, criterion);
        }
        return cases;
    }

    [Theory]
    [MemberData(nameof(StochasticCases))]
    public void StochasticPlannerRanksSchedulesByConfiguredRisk(Benchmark benchmark, int batch,
        Distribution distribution, RobustnessCriterion criterion)
    {
        const int iterations = 12;
        const double lambda = 1.5;
        var problem = problems.Get(benchmark);
        IDurationModel model = distribution == Distribution.TruncatedNormal
            ? new TruncatedNormalDurationModel()
            : new UniformDurationModel();
        var planner = new StochasticRobustPlanner(criterion, monteCarloIterations: iterations,
            candidatePoolSize: 4, riskAversionLambda: lambda);
        var report = planner.SolveStochastic(problem, model, new() { Products = batch, Seed = 42 });

        Assert.Equal(criterion, report.Criterion);
        Assert.NotEmpty(report.AllCandidates);
        Assert.Equal(report.AllCandidates[0], report.BestCandidate);
        var scores = report.AllCandidates.Select(c => c.RobustnessScore).ToArray();
        Assert.Equal(scores.Order(), scores);
        Assert.All(report.AllCandidates, c => Assert.Equal(iterations, c.MonteCarlo.Iterations));

        var best = report.BestCandidate;
        BenchmarkProblems.AssertValid(problem, best.Sequence, batch);
        var samples = best.MonteCarlo;
        Assert.Equal(iterations, samples.SuccessfulRuns);
        double expectedScore = criterion switch
        {
            RobustnessCriterion.ExpectedMakespan => samples.MeanMakespan,
            RobustnessCriterion.Percentile95 => samples.P95Makespan,
            RobustnessCriterion.WorstCase => samples.MaxMakespan,
            RobustnessCriterion.MeanPlusStdDev => samples.MeanMakespan + lambda * samples.StdDevMakespan,
            _ => throw new ArgumentOutOfRangeException(nameof(criterion))
        };
        Assert.Equal(expectedScore, best.RobustnessScore);
    }
}
