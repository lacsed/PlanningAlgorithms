using PlanningAlgorithms.Core;
using PlanningAlgorithms.Metaheuristics;

namespace PlanningAlgorithms.Tests;

[Collection(nameof(BenchmarkProblems))]
public sealed class MetaheuristicsTests(BenchmarkProblems problems)
{
    [Theory]
    [InlineData(Benchmark.SmallFactory, 4)]
    [InlineData(Benchmark.Fms, 2)]
    public void HmmConcatCompletesRepeatedChunks(Benchmark benchmark, int batch)
    {
        var problem = problems.Get(benchmark);
        var result = new HmmConcatAlgorithm().Solve(problem, new() { Products = batch });

        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
        Assert.Equal(batch, result.Metadata!["FullChunks"]);
    }

    [Theory]
    [InlineData(Benchmark.SmallFactory, 2)]
    [InlineData(Benchmark.Fms, 1)]
    public void ScoReproducesScheduleWithSameSeed(Benchmark benchmark, int batch)
    {
        var problem = problems.Get(benchmark);
        var options = new PlanningOptions { Products = batch, Seed = 37 };
        var planner = new ScoAlgorithm(iterations: 12);
        var first = planner.Solve(problem, options);
        var second = planner.Solve(problem, options);

        BenchmarkProblems.AssertValid(problem, first.Sequence, batch);
        Assert.Equal(first.Sequence, second.Sequence);
        Assert.Equal(first.Makespan, second.Makespan);
    }

    [Theory]
    [InlineData(Benchmark.SmallFactory, 3)]
    [InlineData(Benchmark.Fms, 2)]
    [InlineData(Benchmark.Blocking2x2, 1)]
    public void ScoConcatVnsNeverWorsensInitialSchedule(Benchmark benchmark, int batch)
    {
        var problem = problems.Get(benchmark);
        var planner = new ScoConcatVnsAlgorithm(vnsIterations: 12, scoIterations: 12);
        var result = planner.Solve(problem, new() { Products = batch, Seed = 37 });

        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
        Assert.NotNull(result.Metadata);
        var initial = Assert.IsType<float>(result.Metadata["InitialMakespan"]);
        var improved = Assert.IsType<float>(result.Metadata["ImprovedMakespan"]);
        Assert.True(improved <= initial, $"Makespan increased from {initial} to {improved}.");
        Assert.Equal(improved, result.Makespan);
    }
}
