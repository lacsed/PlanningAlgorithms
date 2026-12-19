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
    [InlineData(2, 25f)]
    [InlineData(3, 35f)]
    public void IdleFactorsOverlapByDefault(int batch, float makespan)
    {
        var problem = problems.Get(Benchmark.SmallFactory);
        var planner = new IdleStateFactorizationAlgorithm();
        var result = planner.Solve(problem, new() { Products = batch });

        Assert.True(planner.AllowOverlap);
        Assert.True(Assert.IsType<bool>(result.Metadata!["OverlapUsed"]));
        Assert.Equal(makespan, result.Makespan);
        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
    }

    [Fact]
    public void DisablingOverlapDrainsEachFactorBeforeStartingTheNext()
    {
        var problem = problems.Get(Benchmark.SmallFactory);
        var planner = new IdleStateFactorizationAlgorithm(allowOverlap: false);
        var result = planner.Solve(problem, new() { Products = 2 });

        BenchmarkProblems.AssertValid(problem, result.Sequence, 2);
        Assert.False(Assert.IsType<bool>(result.Metadata!["OverlapUsed"]));
        Assert.Equal(30f, result.Makespan);
        var barrier = result.Trace!.Steps[problem.Depth - 1];
        Assert.True(barrier.IsMarkedState);
        Assert.Equal(0u, barrier.ActiveTasks);
        Assert.Equal(15f, barrier.EndTime);
    }

    [Theory]
    [InlineData(Benchmark.SmallFactory, 2, 25f)]
    [InlineData(Benchmark.Fms, 1, 238f)]
    public void ReducedObserverLiftsToOptimalConcreteSchedule(Benchmark benchmark, int batch, float makespan)
    {
        var problem = problems.Get(benchmark);
        var options = new PlanningOptions { Products = batch };
        var result = new AbstractedSupervisorPlanner().Solve(problem, options);

        // Inspect the quotient used for this search instead of rebuilding the FMS graph.
        var data = result.Metadata!;
        var report = Assert.IsType<AbstractionReport>(data[nameof(AbstractionReport)]);
        Assert.Equal(problem.Supervisor.States.Count(), report.OriginalStates);
        Assert.Equal(problem.Transitions.Values.Sum(row => row.Count), report.OriginalTransitions);
        Assert.InRange(report.AbstractedStates, 1, report.OriginalStates - 1);
        Assert.True(report.AbstractedTransitions > 0);
        Assert.True(report.StateReductionPercent > 0);
        Assert.Equal(100d * (report.OriginalStates - report.AbstractedStates) / report.OriginalStates,
            report.StateReductionPercent, 8);
        Assert.Equal(report.OriginalStates, data[nameof(report.OriginalStates)]);
        Assert.Equal(report.AbstractedStates, data[nameof(report.AbstractedStates)]);
        Assert.Equal(report.StateReductionPercent, data[nameof(report.StateReductionPercent)]);
        Assert.Equal(report.OriginalTransitions, data[nameof(report.OriginalTransitions)]);
        Assert.Equal(report.AbstractedTransitions, data[nameof(report.AbstractedTransitions)]);
        Assert.True(Assert.IsType<bool>(data[nameof(AbstractedSupervisor.ObserverPropertySatisfied)]));
        BenchmarkProblems.AssertValid(problem, result.Sequence, batch);
        Assert.Equal(makespan, result.Makespan);
    }

    [Fact]
    public void ObserverMustExposeRejectionToDistinguishReworkFromAcceptance()
    {
        var problem = new InspectionCell();
        var starts = problem.Events.Where(e => e.IsControllable).ToArray();
        Assert.False(ObserverAlgorithms.ObserverPropertyVerify(problem.Supervisor, starts, out _));

        var rework = new HashSet<AbstractEvent> { problem.Reject };
        var graph = MakespanPreservingAbstraction.Abstract(problem, rework, maxReworkDepth: 1);
        Assert.Equal(problem.Reject, Assert.Single(graph.ObservableUncontrollables));
        Assert.True(graph.ObserverPropertySatisfied);
        Assert.True(ObserverAlgorithms.ObserverPropertyVerify(problem.Supervisor,
            [.. starts, .. graph.ObservableUncontrollables], out _));

        // The order requires one repair: 2 for inspection, then 3 to repair before acceptance.
        var result = new AbstractedSupervisorPlanner(rework, maxReworkDepth: 1).Solve(problem);
        BenchmarkProblems.AssertValid(problem, result.Sequence, 1);
        Assert.Equal(5f, result.Makespan);
        Assert.Equal(problem.Reject, result.Sequence[1]);
        Assert.Equal(result.Sequence, graph.Lift(PlanningHelper.ExtractControllable(result.Sequence)));
    }

    // Hiding Reject makes the inspection and repair states indistinguishable, but only
    // inspection can accept immediately. Repair returns the part for another inspection.
    private sealed class InspectionCell : ISchedulingProblem
    {
        private readonly AbstractEvent _inspect = new Event("inspect", Controllability.Controllable);
        private readonly AbstractEvent _repair = new Event("repair", Controllability.Controllable);
        private readonly AbstractEvent _accept = new Event("accept", Controllability.Controllable);
        public AbstractEvent Reject { get; } = new Event("reject", Controllability.Uncontrollable);

        public InspectionCell()
        {
            var idle = new State("idle", Marking.Marked);
            var inspecting = new State("inspecting", Marking.Unmarked);
            var rejected = new State("rejected", Marking.Unmarked);
            Supervisor = new DeterministicFiniteAutomaton(new Transition[]
            {
                (idle, _inspect, inspecting), (inspecting, _accept, idle),
                (inspecting, Reject, rejected), (rejected, _repair, inspecting)
            }, idle, "Inspection");
            Transitions = Supervisor.Transitions.GroupBy(t => t.Origin)
                .ToDictionary(g => g.Key, g => g.ToDictionary(t => t.Trigger, t => t.Destination));
        }

        public DeterministicFiniteAutomaton Supervisor { get; }
        public Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> Transitions { get; }
        public IEnumerable<AbstractEvent> Events => Supervisor.Events;
        public AbstractState InitialState => Supervisor.InitialState;
        public AbstractState TargetState => InitialState;
        public int Depth => 4;
        public Restriction InitialRestrition(int products) =>
            new(Events.Where(e => e.IsControllable).Select(e => (e, (uint)products)));
        public Scheduler InitialScheduler => new(Events.Select(e => (e, e.IsControllable ? 0f : float.PositiveInfinity)),
            [(_inspect, Reject, 2f), (_repair, _accept, 3f)]);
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
