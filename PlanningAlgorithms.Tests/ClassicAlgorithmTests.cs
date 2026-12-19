using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;

namespace PlanningAlgorithms.Tests;

/// <summary>Integration checks against the PlanningDES factory models.</summary>
[Collection(nameof(BenchmarkProblems))]
public sealed class ClassicAlgorithmTests(BenchmarkProblems problems)
{
    private static readonly IPlanningAlgorithm[] Planners =
        [new HmmAlgorithm(), new PmtAlgorithm(), new PmlAlgorithm()];

    [Theory]
    [InlineData(Benchmark.SmallFactory, 2)]
    [InlineData(Benchmark.Fms, 1)]
    public void LocalSupervisorsMatchMonolithicMakespans(Benchmark benchmark, int batch)
    {
        var problem = problems.Get(benchmark);
        var localOptions = new PlanningOptions { Products = batch, UseModularSupervisors = true };
        foreach (var planner in Planners)
        {
            var global = planner.Solve(problem, new() { Products = batch });
            var local = planner.Solve(problem, localOptions);

            Assert.False(Assert.IsType<bool>(global.Metadata!["UsedModularSupervisors"]));
            Assert.True(Assert.IsType<bool>(local.Metadata!["UsedModularSupervisors"]));
            Assert.True(global.Validation?.IsValid);
            Assert.True(local.Validation?.IsValid);
            BenchmarkProblems.AssertValid(problem, local.Sequence, batch);
            Assert.Equal(global.Makespan, local.Makespan);
            if (benchmark == Benchmark.SmallFactory || planner is HmmAlgorithm)
                Assert.Equal(benchmark == Benchmark.SmallFactory ? 25f : 238f, local.Makespan);
        }
    }

    /// <summary>Both sequence APIs retain the controllable order of the corresponding planner.</summary>
    [Fact]
    public void StandardAndExplicitOrdersAgree()
    {
        var problem = new SmallFactory();
        var restriction = problem.InitialRestrition(2);
        int depth = 2 * problem.Depth;
        var legacy = new[]
        {
            Algorithms.HMM(problem, products: 2, limiar: 0),
            Algorithms.PMT(problem, products: 2, controllableFirst: true),
            Algorithms.PML(problem, products: 2, controllableFirst: true)
        };
        var custom = new[]
        {
            new HmmAlgorithm().Solve(problem, restriction, depth),
            new PmtAlgorithm().Solve(problem, restriction, depth),
            new PmlAlgorithm().Solve(problem, restriction, depth)
        };

        for (int i = 0; i < Planners.Length; i++)
        {
            var planner = Planners[i];
            var result = planner.Solve(problem, new() { Products = 2 });
            Assert.Equal(planner.Name, result.AlgorithmName);
            Assert.Equal(depth, result.Sequence.Length);
            Assert.True(result.Validation?.IsValid);
            Assert.True(custom[i].Validation?.IsValid);
            Assert.Equal(result.Sequence, custom[i].Sequence);
            Assert.Equal(PlanningHelper.ExtractControllable(legacy[i]), PlanningHelper.ExtractControllable(result.Sequence));
            Assert.Equal(25f, result.Makespan);
            Assert.True(result.TotalEnergy > 0);
            Assert.True(result.NodesExplored >= depth);
            Assert.Equal(result.Sequence, result.Trace!.Steps.Select(s => s.Event));
            Assert.Equal(result.Makespan, result.Metrics!.Makespan);
            Assert.Equal(result.TotalEnergy, result.Metrics.TotalEnergy);
            Assert.Equal(result.ElapsedMilliseconds, result.Metrics.ComputationTimeMs);
        }
    }

    /// <summary>A single named assembly has a different depth from a standard pair.</summary>
    [Fact]
    public void NamedOrderOverridesProductsForSearchAndValidation()
    {
        var problem = problems.Get(Benchmark.Fms);
        var options = new PlanningOptions
        {
            Products = 5,
            ProductBatch = new Dictionary<string, int> { ["ProductB"] = 1 }
        };
        foreach (var planner in Planners)
        {
            var result = planner.Solve(problem, options);
            Assert.Equal(25, result.Sequence.Length);
            Assert.True(result.Validation?.IsValid);
            Assert.True(result.Trace?.ReachedTargetState);
        }
    }

    /// <summary>Seed and model overrides affect the same replay used for reported statistics.</summary>
    [Fact]
    public void ReplayUsesOptionsAndCanSkipValidation()
    {
        var problem = new SmallFactory();
        var options = new PlanningOptions
        {
            Products = 3, Seed = 7, ValidateResult = false,
            DurationModel = new UniformDurationModel(0.9f),
            EnergyProfile = new EnergyProfile(problem.Events.ToDictionary(e => e, _ => 2d),
                new Dictionary<string, double>(), DefaultActivePowerRate: 0)
        };
        var result = new PmlAlgorithm().Solve(problem, options);
        var starts = PlanningHelper.ExtractControllable(result.Sequence);
        var replay = TimedSequenceSimulator.Simulate(problem, starts, durationModel: options.DurationModel,
            rng: new Random(options.Seed), autoCompleteUncontrollables: true);
        Assert.Equal(replay.Makespan, result.Makespan);
        Assert.Equal(24d, result.TotalEnergy);
        Assert.Equal(PlanningHelper.CompleteControllableSequence(problem, starts, options), result.Sequence);
        Assert.Null(result.Validation);
        Assert.Null(result.Metrics!.IsValid);
    }

    /// <summary>Validation checks the requested quantity, even when a prefix reaches the target.</summary>
    [Fact]
    public void BuildResultReportsMissingProductionAndPreservesMetadata()
    {
        var problem = new SmallFactory();
        var metadata = new Dictionary<string, object> { ["iteration"] = 4 };
        var result = PlanningHelper.BuildResult("prefix", problem, Algorithms.PMT(problem, 1), 3, 7,
            new() { Products = 2 }, metadata);
        Assert.False(result.Validation!.FulfilledBatchGoal);
        Assert.False(result.Metrics!.IsValid);
        Assert.Same(metadata, result.Metadata);
    }

    /// <summary>Zero units require no expansions; unsupported orders must not silently use one batch.</summary>
    [Fact]
    public void EmptyAndUnsupportedOrdersAreDistinct()
    {
        var problem = new SmallFactory();
        foreach (var planner in Planners)
        {
            var result = planner.Solve(problem, new() { Products = 0 });
            Assert.Empty(result.Sequence);
            Assert.Equal(0, result.NodesExplored);
            Assert.True(result.Validation?.IsValid);
            Assert.Throws<TimeoutException>(() => planner.Solve(problem, new() { MaxTimeMs = 0 }));
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => PlanningHelper.ResolveBatch(problem, new() { Products = -1 }));
        Assert.Throws<ArgumentException>(() => PlanningHelper.ResolveBatch(problem,
            new() { ProductBatch = new Dictionary<string, int> { ["unknown"] = 1 } }));
    }
}
