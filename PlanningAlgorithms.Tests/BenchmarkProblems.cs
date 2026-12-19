using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Problems.Fjsp;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Tests;

public enum Benchmark { SmallFactory, Fms, EzpeletaFms, Blocking2x2 }

// Synthesize each supervisor once. Tests in the collection run serially and only read the models.
[CollectionDefinition(nameof(BenchmarkProblems))]
public sealed class BenchmarkCollection : ICollectionFixture<BenchmarkProblems>;

public sealed class BenchmarkProblems
{
    private readonly Dictionary<Benchmark, ISchedulingProblem> _models = new();

    public ISchedulingProblem Get(Benchmark benchmark)
    {
        if (_models.TryGetValue(benchmark, out var model)) return model;
        return _models[benchmark] = benchmark switch
        {
            Benchmark.SmallFactory => new SmallFactory(),
            Benchmark.Fms => new FlexibleManufacturingSystem(),
            Benchmark.EzpeletaFms => new EzpeletaFms(),
            Benchmark.Blocking2x2 => FjspTranslator.Translate(FjspBenchmarks.CreateSmall2x2()),
            _ => throw new ArgumentOutOfRangeException(nameof(benchmark))
        };
    }

    internal static void AssertValid(ISchedulingProblem problem, AbstractEvent[] sequence, int batch)
    {
        var validation = SequenceValidator.Validate(problem, sequence, products: batch, checkTiming: true);
        Assert.True(validation.IsValid, string.Join(Environment.NewLine, validation.Violations));
        Assert.True(validation.FulfilledBatchGoal);
        Assert.True(validation.ReachedTargetState);
    }
}
