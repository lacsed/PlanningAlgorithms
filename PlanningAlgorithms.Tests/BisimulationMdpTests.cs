using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;
using DFA = UltraDES.DeterministicFiniteAutomaton;

namespace PlanningAlgorithms.Tests;

public sealed class BisimulationMdpTests
{
    private const double Gamma = 0.7;
    private const double Exact = 1e-8;

    public static TheoryData<string> Benchmarks => new()
    {
        "SmallFactory", "IndustrialTransferLine", "LinearClusterTool", "FlexibleManufacturingSystem",
        "EzpeletaFms", "AgvTransferSystem", "ParametricFms", "ReworkManufacturingCell", "4M-2B"
    };

    internal static ISchedulingProblem Create(string name) => name switch
    {
        "SmallFactory" => new SmallFactory(),
        "IndustrialTransferLine" => new IndustrialTransferLine(),
        "LinearClusterTool" => new LinearClusterTool(),
        "FlexibleManufacturingSystem" => new FlexibleManufacturingSystem(),
        "EzpeletaFms" => new EzpeletaFms(),
        "AgvTransferSystem" => new AgvTransferSystem(5, true),
        "ParametricFms" => new ParametricFms(3, 1, 2, true),
        "ReworkManufacturingCell" => new ReworkManufacturingCell(),
        "4M-2B" => new FourMachineTwoBufferSystem(),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    private static (double DeltaV, double DeltaQ) Compare(SctMdpModel mono, MviSolution sm, int[] block, SctMdpModel quotient,
        MviSolution sq, Func<int, int>? map = null)
    {
        double dv = 0, dq = 0;
        for (int x = 0; x < mono.StateCount; x++)
        {
            int b = map is null ? block[x] : map(x);
            dv = Math.Max(dv, Math.Abs(sm.Values[x] - sq.Values[b]));
            foreach (int a in mono.ControllableEvents[x])
            {
                int qb = quotient.ControllableSuccessor(b, a);
                Assert.True(qb >= 0, $"Action {mono.Events[a]} missing in block {b}.");
                dq = Math.Max(dq, Math.Abs(sm.ControllableValue(x, a)!.Value - sq.ControllableValue(b, a)!.Value));
            }
            Assert.Equal(mono.ControllableEvents[x].Length, quotient.ControllableEvents[b].Length);
            if (sm.UncontrollableValue(x) is double u)
                dq = Math.Max(dq, Math.Abs(u - sq.UncontrollableValue(b)!.Value));
        }
        return (dv, dq);
    }

    [Theory]
    [MemberData(nameof(Benchmarks))]
    public void MonolithicBisimulationPreservesValuesAndActionValues(string name)
    {
        var problem = Create(name);
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var sm = ModifiedValueIterationSolver.Solve(mono, Gamma, 1e-13);
        var quotient = MdpBisimulationReducer.Reduce(mono);
        var sq = ModifiedValueIterationSolver.Solve(quotient.Quotient, Gamma, 1e-13);

        var (dv, dq) = Compare(mono, sm, quotient.StateToBlock, quotient.Quotient, sq);
        Assert.True(dv < Exact, $"max |dV| = {dv}");
        Assert.True(dq < Exact, $"max |dQ| = {dq}");
        Assert.True(quotient.QuotientStates <= mono.StateCount);

        // Identical ranked action lists, hence identical TSG decisions.
        for (int x = 0; x < mono.StateCount; x++)
        {
            Assert.Equal(DecisionOrder(sm, mono, x), DecisionOrder(sq, quotient.Quotient, quotient.StateToBlock[x]));
            var enabled = mono.ControllableEvents[x].Concat(mono.UncontrollableEvents[x]).Select(i => mono.Events[i]);
            Assert.Equal(sm.RankedActions(x).Select(r => (mono.Events[r.EventId], Math.Round(r.Value, 9))),
                QuotientPolicy.Rank(sq, quotient.StateToBlock[x], enabled).Select(r => (r.Event, Math.Round(r.Value, 9))));
        }
    }

    [Theory]
    [MemberData(nameof(Benchmarks))]
    public void CompositionalReductionPreservesMonolithicValues(string name)
    {
        var problem = Create(name);
        var modular = Assert.IsAssignableFrom<IModularSchedulingProblem>(problem);
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var sm = ModifiedValueIterationSolver.Solve(mono, Gamma, 1e-13);
        var comp = CompositionalMdpBisimulation.Reduce(modular);
        var sc = ModifiedValueIterationSolver.Solve(comp.Quotient.Quotient, Gamma, 1e-13);

        var table = problem.Transitions;
        var map = new Dictionary<ModularState, AbstractState> { [modular.InitialModularState] = problem.InitialState };
        var stack = new Stack<ModularState>();
        stack.Push(modular.InitialModularState);
        int visited = 0;
        double dv = 0, dq = 0;
        while (stack.Count > 0)
        {
            var s = stack.Pop();
            var g = map[s];
            visited++;
            Assert.True(mono.TryGetIndex(g, out int x));
            int b = comp.BlockOf(s);
            dv = Math.Max(dv, Math.Abs(sm.Values[x] - sc.Values[b]));
            Assert.Equal(DecisionOrder(sm, mono, x), DecisionOrder(sc, comp.Quotient.Quotient, b));
            foreach (int a in mono.ControllableEvents[x])
                dq = Math.Max(dq, Math.Abs(sm.ControllableValue(x, a)!.Value - sc.ControllableValue(b, a)!.Value));
            if (sm.UncontrollableValue(x) is double u)
                dq = Math.Max(dq, Math.Abs(u - sc.UncontrollableValue(b)!.Value));
            foreach (var e in modular.GetEnabledEvents(s))
                if (modular.TryTransition(s, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    map[next] = table[g][e];
                    stack.Push(next);
                }
        }
        Assert.Equal(mono.StateCount, visited);
        Assert.True(dv < Exact, $"max |dV| = {dv}");
        Assert.True(dq < Exact, $"max |dQ| = {dq}");
    }

    [Theory]
    [MemberData(nameof(Benchmarks))]
    public void TimedSequencesAndMakespansCoincide(string name)
    {
        var problem = Create(name);
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var sm = ModifiedValueIterationSolver.Solve(mono, Gamma, 1e-12);
        var quotient = MdpBisimulationReducer.Reduce(mono);
        var sq = ModifiedValueIterationSolver.Solve(quotient.Quotient, Gamma, 1e-12);

        var monoSeq = TimedSequenceGeneration.Generate(problem, 2, s => Rank(sm, mono, mono.TryGetIndex(s, out int x) ? x : -1));
        var table = problem.Transitions;
        var bisimSeq = TimedSequenceGeneration.Generate(problem, 2, s =>
        {
            mono.TryGetIndex(s, out int x);
            return QuotientPolicy.Rank(sq, quotient.StateToBlock[x], table.TryGetValue(s, out var row) ? row.Keys : []);
        });
        Assert.True(monoSeq.Completed);
        Assert.Equal(monoSeq.Sequence, bisimSeq.Sequence);
        var modular = (IModularSchedulingProblem)problem;
        var comp = CompositionalMdpBisimulation.Reduce(modular);
        var sc = ModifiedValueIterationSolver.Solve(comp.Quotient.Quotient, Gamma, 1e-12);
        var compSeq = TimedSequenceGeneration.GenerateModular(modular, 2,
            s => QuotientPolicy.Rank(sc, comp.BlockOf(s), modular.GetEnabledEvents(s)));
        Assert.Equal(monoSeq.Sequence, compSeq.Sequence);

        float makespan = TimedSequenceSimulator.Simulate(problem, monoSeq.Sequence).Makespan;
        Assert.Equal(makespan, TimedSequenceSimulator.Simulate(problem, bisimSeq.Sequence).Makespan);
        var validation = SequenceValidator.Validate(problem, monoSeq.Sequence, products: 2, checkTiming: true);
        Assert.True(validation.IsValid, string.Join(Environment.NewLine, validation.Violations));
    }

    // Ranked decisions: controllable events by label, all uncontrollable events as one "wait" decision.
    private static string[] DecisionOrder(MviSolution solution, SctMdpModel model, int state) =>
        solution.RankedActions(state)
            .Select(r => model.Events[r.EventId].IsControllable ? model.Events[r.EventId].ToString()! : "wait")
            .Distinct().ToArray();

    private static (AbstractEvent, double)[] Rank(MviSolution solution, SctMdpModel model, int state) =>
        state < 0 ? [] : solution.RankedActions(state).Select(r => (model.Events[r.EventId], r.Value)).ToArray();

    [Fact]
    public void CounterexampleBisimulationChoosesAlpha3WhileAdditiveLocalModularChoosesAlpha2()
    {
        var problem = new FourMachineTwoBufferSystem();
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var sm = ModifiedValueIterationSolver.Solve(mono, Gamma, 1e-13);
        var state = problem.FindState("I", "I", "I", "W", "F", "1");
        Assert.True(mono.TryGetIndex(state, out int x));

        int a2 = Array.IndexOf(mono.Events, problem.Start(2));
        int a3 = Array.IndexOf(mono.Events, problem.Start(3));
        Assert.Equal(5.877, sm.ControllableValue(x, a2)!.Value, 3);
        Assert.Equal(7.314, sm.ControllableValue(x, a3)!.Value, 3);

        var quotient = MdpBisimulationReducer.Reduce(mono);
        var sq = ModifiedValueIterationSolver.Solve(quotient.Quotient, Gamma, 1e-13);
        int b = quotient.StateToBlock[x];
        Assert.Equal(sm.ControllableValue(x, a3)!.Value, sq.ControllableValue(b, a3)!.Value, 9);
        Assert.Equal(sm.ControllableValue(x, a2)!.Value, sq.ControllableValue(b, a2)!.Value, 9);
        Assert.Equal(problem.Start(3), quotient.Quotient.Events[sq.RankedActions(b)[0].EventId]);

        var comp = CompositionalMdpBisimulation.Reduce(problem);
        var sc = ModifiedValueIterationSolver.Solve(comp.Quotient.Quotient, Gamma, 1e-13);
        var modularState = FindModularState(problem, state);
        int cb = comp.BlockOf(modularState);
        Assert.Equal(sm.ControllableValue(x, a3)!.Value, sc.ControllableValue(cb, a3)!.Value, 9);
        Assert.Equal(problem.Start(3), comp.Quotient.Quotient.Events[sc.RankedActions(cb)[0].EventId]);

        var additive = new LocalModularAdditivePolicy(problem, Gamma).RankedEvents(modularState);
        Assert.Equal(problem.Start(2), additive[0].Event);
        Assert.Equal(9.467, additive.Single(p => p.Event.Equals(problem.Start(2))).Value, 3);
        Assert.Equal(9.000, additive.Single(p => p.Event.Equals(problem.Start(3))).Value, 3);
    }

    private static ModularState FindModularState(FourMachineTwoBufferSystem problem, AbstractState target)
    {
        var map = new Dictionary<ModularState, AbstractState> { [problem.InitialModularState] = problem.InitialState };
        var stack = new Stack<ModularState>();
        stack.Push(problem.InitialModularState);
        while (stack.Count > 0)
        {
            var s = stack.Pop();
            if (map[s].Equals(target)) return s;
            foreach (var e in problem.GetEnabledEvents(s))
                if (problem.TryTransition(s, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    map[next] = problem.Transitions[map[s]][e];
                    stack.Push(next);
                }
        }
        throw new InvalidOperationException("State not reachable.");
    }

    [Fact]
    public void SmallFactoryMatchesThesisValues()
    {
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(new SmallFactory()));
        var s = ModifiedValueIterationSolver.Solve(mono, Gamma, 1e-13);
        double Value(string label) => s.Values[Array.IndexOf(mono.Labels, label)];
        Assert.Equal(6, mono.StateCount);
        Assert.Equal(2.86, Value("I|I|E"), 2);
        Assert.Equal(2.66, Value("W|I|E"), 2);
        Assert.Equal(3.80, Value("I|I|F"), 2);
        Assert.Equal(4.00, Value("I|W|E"), 2);
        Assert.Equal(2.86, Value("W|W|E"), 2);
        Assert.Equal(2.66, Value("I|W|F"), 2);
    }

    [Fact]
    public void CliAlgorithmsAreRegistered()
    {
        var planner = new BisimulationMdpPlanningAlgorithm();
        var result = planner.Solve(new SmallFactory(), new PlanningOptions { Products = 2 });
        Assert.Equal(25f, result.Makespan);
        Assert.Equal("monolithic", result.Metadata!["Reduction"]);
        var modular = new BisimulationMdpPlanningAlgorithm(new BisimulationMdpConfig
            { Reduction = BisimulationReductionKind.Compositional });
        var modularResult = modular.Solve(new IndustrialTransferLine(), new PlanningOptions { Products = 2 });
        Assert.Equal("compositional", modularResult.Metadata!["Reduction"]);
        Assert.Equal(140f, modularResult.Makespan);
    }
}

/// <summary>Three identical two-state machines in parallel, each guarded by its own copy of a redundant supervisor.</summary>
public sealed class SymmetricRedundantSystem : ISchedulingProblem, IModularSchedulingProblem
{
    private readonly Lazy<Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>>> _transitions;
    private readonly Lazy<DFA> _supervisor;
    private readonly ModularSupervisorEngine _engine;

    public SymmetricRedundantSystem(int units = 3, int redundantCopies = 2)
    {
        var events = new List<AbstractEvent>();
        var plants = new List<DFA>();
        var locals = new List<DFA>();
        var clocks = new List<(AbstractEvent, AbstractEvent, float)>();
        for (int i = 1; i <= units; i++)
        {
            var start = new Event($"a{i}", Controllability.Controllable);
            var end = new Event($"b{i}", Controllability.Uncontrollable);
            events.Add(start);
            events.Add(end);
            var idle = new ExpandedState($"I{i}", 0, Marking.Marked);
            var busy = new ExpandedState($"W{i}", 1);
            var machine = new DFA(new Transition[] { (idle, start, busy), (busy, end, idle) }, idle, $"M{i}");
            plants.Add(machine);
            clocks.Add((start, end, 2f + i));
            for (int c = 0; c < redundantCopies; c++)
            {
                // Two idle copies and two busy copies with identical futures: a redundant but deterministic supervisor.
                var i0 = new ExpandedState($"I0_{i}_{c}", 0, Marking.Marked);
                var i1 = new ExpandedState($"I1_{i}_{c}", 0, Marking.Marked);
                var w0 = new ExpandedState($"W0_{i}_{c}", 0);
                var w1 = new ExpandedState($"W1_{i}_{c}", 0);
                var redundant = new DFA(new Transition[]
                {
                    (i0, start, w0), (i1, start, w1), (w0, end, i1), (w1, end, i0)
                }, i0, $"S{i}_{c}");
                locals.Add(machine.ParallelCompositionWith(redundant));
            }
        }
        Events = events;
        Plants = plants;
        Specifications = [];
        LocalSupervisors = locals;
        _engine = new ModularSupervisorEngine(locals);
        InitialModularState = new ModularState(locals.Select(l => l.InitialState).ToArray());
        _supervisor = new Lazy<DFA>(() => plants.Aggregate((a, b) => a.ParallelCompositionWith(b)));
        _transitions = new Lazy<Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>>>(() =>
            Supervisor.Transitions.GroupBy(t => t.Origin)
                .ToDictionary(g => g.Key, g => g.ToDictionary(t => t.Trigger, t => t.Destination)));
        TimeTable = clocks;
    }

    private List<(AbstractEvent, AbstractEvent, float)> TimeTable { get; }
    public DFA Supervisor => _supervisor.Value;
    public IEnumerable<AbstractEvent> Events { get; }
    public Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> Transitions => _transitions.Value;
    public int Depth => 2 * Plants.Count;
    public Scheduler InitialScheduler => new(Events.Select(e => (e, e.IsControllable ? 0f : float.PositiveInfinity)), TimeTable);
    public AbstractState InitialState => Supervisor.InitialState;
    public AbstractState TargetState => InitialState;
    public Restriction InitialRestrition(int products) => new(Events.Where(e => e.IsControllable).Select(e => (e, (uint)products)));
    public IReadOnlyList<DFA> Plants { get; }
    public IReadOnlyList<DFA> Specifications { get; }
    public IReadOnlyList<DFA> LocalSupervisors { get; }
    public ModularState InitialModularState { get; }
    public ModularState TargetModularState => InitialModularState;
    public Restriction InitialModularRestriction(int products) => InitialRestrition(products);
    public ISet<AbstractEvent> GetEnabledEvents(ModularState state) => _engine.GetEnabledEvents(state);
    public bool TryTransition(ModularState state, AbstractEvent e, out ModularState? nextState) =>
        _engine.TryTransition(state, e, out nextState);
}

public sealed class SymmetricReductionTests
{
    [Fact]
    public void RedundantSymmetricLocalSupervisorsAreReducedBeforeAndDuringComposition()
    {
        var problem = new SymmetricRedundantSystem(units: 3, redundantCopies: 2);
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var sm = ModifiedValueIterationSolver.Solve(mono, 0.7, 1e-13);
        var comp = CompositionalMdpBisimulation.Reduce(problem);
        var sc = ModifiedValueIterationSolver.Solve(comp.Quotient.Quotient, 0.7, 1e-13);

        Assert.Contains(comp.Report.ReducedLocalStates.Zip(comp.Report.LocalStates), p => p.First < p.Second);
        // Local reduction halves every redundant supervisor (4 -> 2); the composed product never exceeds the
        // monolithic product of the non-redundant units, although the unreduced locals would multiply copies.
        Assert.All(comp.Report.ReducedLocalStates.Zip(comp.Report.LocalStates), p => Assert.True(p.First < p.Second));
        Assert.True(comp.Report.PeakStates <= mono.StateCount,
            $"peak {comp.Report.PeakStates} vs mono {mono.StateCount}");
        Assert.True(comp.Report.LocalStates.Aggregate(1, (a, b) => a * b) > mono.StateCount);

        var modular = (IModularSchedulingProblem)problem;
        var table = problem.Transitions;
        var map = new Dictionary<ModularState, AbstractState> { [modular.InitialModularState] = problem.InitialState };
        var stack = new Stack<ModularState>();
        stack.Push(modular.InitialModularState);
        double dv = 0, dq = 0;
        while (stack.Count > 0)
        {
            var s = stack.Pop();
            mono.TryGetIndex(map[s], out int x);
            int b = comp.BlockOf(s);
            dv = Math.Max(dv, Math.Abs(sm.Values[x] - sc.Values[b]));
            foreach (int a in mono.ControllableEvents[x])
                dq = Math.Max(dq, Math.Abs(sm.ControllableValue(x, a)!.Value - sc.ControllableValue(b, a)!.Value));
            foreach (var e in modular.GetEnabledEvents(s))
                if (modular.TryTransition(s, e, out var next) && next is not null && !map.ContainsKey(next))
                {
                    map[next] = table[map[s]][e];
                    stack.Push(next);
                }
        }
        Assert.True(map.Count >= mono.StateCount);
        Assert.True(dv < 1e-8, $"dV {dv}");
        Assert.True(dq < 1e-8, $"dQ {dq}");
    }

    [Fact]
    public void LabelAbstractingBisimulationCanBeCoarserButKeepsStateValues()
    {
        var problem = new AgvTransferSystem(5, true);
        var mono = SctMdpModel.FromSystem(new MonolithicLogicalSystem(problem));
        var sm = ModifiedValueIterationSolver.Solve(mono, 0.7, 1e-13);
        var preserving = MdpBisimulationReducer.Reduce(mono);
        var abstracting = MdpBisimulationReducer.Reduce(mono, BisimulationMode.LabelAbstracting);
        var sa = ModifiedValueIterationSolver.Solve(abstracting.Quotient, 0.7, 1e-13);
        Assert.True(abstracting.QuotientStates < preserving.QuotientStates);
        double dv = 0;
        for (int x = 0; x < mono.StateCount; x++)
            dv = Math.Max(dv, Math.Abs(sm.Values[x] - sa.Values[abstracting.StateToBlock[x]]));
        Assert.True(dv < 1e-8);
    }
}
