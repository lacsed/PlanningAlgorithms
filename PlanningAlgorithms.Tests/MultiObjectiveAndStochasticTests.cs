using PlanningAlgorithms.Core;
using PlanningAlgorithms.MultiObjective;
using PlanningAlgorithms.Stochastic;
using PlanningDES;
using PlanningDES.Simulation;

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
        var options = new PlanningOptions { Products = batch, Seed = 42 };
        var result = planner.SolvePareto(problem, options);
        var hmm = new HmmAlgorithm().Solve(problem, options);
        var frontier = result.ParetoFrontier;

        Assert.NotEmpty(frontier);
        Assert.Contains(frontier, s => s.Makespan <= hmm.Makespan && s.TotalEnergy <= hmm.TotalEnergy);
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

    [Fact]
    public void ParallelMonteCarloReproducesSamplesAndRankingWithSameSeed()
    {
        var problem = problems.Get(Benchmark.SmallFactory);
        var planner = new StochasticRobustPlanner(monteCarloIterations: 64, candidatePoolSize: 4);
        var options = new PlanningOptions { Products = 3, Seed = 37 };
        var first = planner.SolveStochastic(problem, new UniformDurationModel(), options);
        var second = planner.SolveStochastic(problem, new UniformDurationModel(), options);

        Assert.True(first.BestCandidate.MonteCarlo.StdDevMakespan > 0);
        Assert.Equal(planner.MonteCarloIterations, first.BestCandidate.MonteCarlo.MakespanSamples.Count);
        Assert.Equal(first.AllCandidates.Count, second.AllCandidates.Count);
        foreach (var (a, b) in first.AllCandidates.Zip(second.AllCandidates))
        {
            Assert.Equal(a.CandidateName, b.CandidateName);
            Assert.Equal(a.Sequence, b.Sequence);
            Assert.Equal(a.MonteCarlo.MakespanSamples, b.MonteCarlo.MakespanSamples);
            Assert.Equal(a.MonteCarlo.MeanEnergy, b.MonteCarlo.MeanEnergy);
            Assert.Equal(a.RobustnessScore, b.RobustnessScore);
        }
    }

    [Fact]
    public void ArrivalDuringProcessingPreservesExecutedPrefixAndCompletesBothOrders()
    {
        var problem = problems.Get(Benchmark.SmallFactory);
        var current = new HmmAlgorithm().Solve(problem, new() { Products = 2 });
        var arrival = new DemandArrival(5f, problem.InitialRestrition(1), "Urgent part", NewDemandWeight: 0.9);
        var scenario = new StochasticDemandScenario("Mid-cycle", problem.InitialRestrition(2), [arrival]);
        var result = new DynamicDemandReplanner().Replan(problem, current.Sequence, scenario);

        Assert.True(result.IsValid);
        var validation = SequenceValidator.Validate(problem, result.CombinedSequence,
            batchRestriction: scenario.TotalDemand(), checkTiming: true);
        Assert.True(validation.IsValid, string.Join(Environment.NewLine, validation.Violations));
        Assert.True(validation.FulfilledBatchGoal);
        var metrics = Assert.Single(result.ArrivalMetrics);
        Assert.Equal(1, metrics.PrefixLength);
        Assert.Equal(current.Sequence[0], result.CombinedSequence[0]);
        Assert.Equal(arrival.ArrivalTime, result.ArrivalTime);
        // The first part is already on M1. The urgent part takes the second slot, not the last.
        Assert.Equal(35f, result.TotalMakespan);
        Assert.Equal(result.EventTimes[^1], result.TotalMakespan);
        Assert.Equal(25f, result.NewDemandCompletionTime);
        Assert.Equal(20f, metrics.ResponseTime);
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
