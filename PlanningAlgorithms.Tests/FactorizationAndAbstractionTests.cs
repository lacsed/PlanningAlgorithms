using PlanningAlgorithms.Abstraction;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Factorization;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Tests;

[Collection(nameof(BenchmarkProblems))]
public sealed class FactorizationAndAbstractionTests(BenchmarkProblems problems)
{
    [Theory]
    [InlineData(Benchmark.SmallFactory)]
    [InlineData(Benchmark.Fms)]
    public void SymmetricallyReachableIdleStatesAreMarkedAndInactive(Benchmark benchmark)
    {
        var problem = problems.Get(benchmark);
        var idle = new IdleStateFactorizationAlgorithm().FindSymmetricallyReachableIdleStates(problem);

        Assert.NotEmpty(idle);
        Assert.All(idle, state =>
        {
            Assert.True(state.IsMarked);
            Assert.Equal(0u, state.ActiveTasks());
        });
    }

    [Theory]
    [InlineData(Benchmark.SmallFactory, 3, 2)]
    [InlineData(Benchmark.Fms, 2, 1)]
    public void IdleFactorsAndRemainderFulfillOrder(Benchmark benchmark, int batch, int factorSize)
    {
        var problem = problems.Get(benchmark);
        var planner = new IdleStateFactorizationAlgorithm(factorBatchSize: factorSize);
        var result = planner.Solve(problem, new() { Products = batch });

        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
        Assert.NotNull(result.Metadata);
        Assert.Equal(factorSize, result.Metadata["FactorSize"]);
        Assert.Equal(batch / factorSize, result.Metadata["Quotients"]);
        Assert.Equal(batch % factorSize, result.Metadata["Remainder"]);
    }

    [Theory]
    [InlineData(Benchmark.SmallFactory, 2)]
    [InlineData(Benchmark.Fms, 1)]
    public void AbstractPlanLiftsToConcreteSupervisor(Benchmark benchmark, int batch)
    {
        var problem = problems.Get(benchmark);
        var options = new PlanningOptions { Products = batch };
        var result = new AbstractedSupervisorPlanner().Solve(problem, options);

        // Inspect the quotient used for this search instead of rebuilding the FMS graph.
        var report = Assert.IsType<AbstractionReport>(result.Metadata![nameof(AbstractionReport)]);
        Assert.Equal(problem.Supervisor.States.Count(), report.OriginalStates);
        Assert.InRange(report.AbstractedStates, 1, report.OriginalStates);
        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
        if (benchmark == Benchmark.SmallFactory)
            Assert.Equal(new HmmAlgorithm().Solve(problem, options).Makespan, result.Makespan);
    }

    [Fact]
    public void ReworkBudgetAppliesAcrossRepeatedFactoryCycles()
    {
        var problem = problems.Get(Benchmark.SmallFactory);
        var rework = problem.Events.First(e => !e.IsControllable);
        var events = new HashSet<AbstractEvent> { rework };
        var options = new PlanningOptions { Products = 2, MaxTimeMs = 5000 };
        var planner = new AbstractedSupervisorPlanner(events, maxReworkDepth: 2);
        var result = planner.Solve(problem, options);

        BenchmarkProblems.AssertValid(problem, result.Sequence, options.Products);
        Assert.Equal(2, result.Sequence.Count(e => e.Equals(rework)));
        var report = Assert.IsType<AbstractionReport>(result.Metadata![nameof(AbstractionReport)]);
        Assert.Equal(1, report.ReworkEventsHandled);

        var graph = MakespanPreservingAbstraction.Abstract(problem, events, maxReworkDepth: 1);
        Assert.Throws<InvalidOperationException>(() => graph.Lift(result.Sequence));
        var limited = new AbstractedSupervisorPlanner(events, maxReworkDepth: 1);
        Assert.Throws<InvalidOperationException>(() => limited.Solve(problem, options));
    }
}
