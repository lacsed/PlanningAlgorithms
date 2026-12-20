using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;
using DFA = UltraDES.DeterministicFiniteAutomaton;

namespace PlanningAlgorithms.Mdp;

/// <summary>Counterexample to the local modular MDP policy of Daniel's thesis (parecer, Section 3.2).</summary>
/// <remarks>
/// <para>M1 feeds B1 (capacity 1), which feeds M3. M2 and M3 feed B2 (capacity 2), which feeds M4.
/// The local supervisors are E_B1 over {M1, M3} and E_B2 over {M2, M3, M4}; they are non-conflicting.</para>
/// <para>In state (M1=I, M2=I, M3=I, M4=W, B1=F, B2=1) the monolithic MDP prefers α3 (Q ≈ 7.314) over
/// α2 (Q ≈ 5.877) for γ = 0.7, while the additive TSG-LM policy prefers α2.</para>
/// </remarks>
public sealed class FourMachineTwoBufferSystem : ISchedulingProblem, IModularSchedulingProblem
{
    private readonly Lazy<DFA> _supervisor;
    private readonly Lazy<Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>>> _transitions;
    private readonly Dictionary<int, AbstractEvent> _events;
    private readonly ModularSupervisorEngine _engine;

    /// <summary>Builds the plants, buffer specifications and supervisors.</summary>
    public FourMachineTwoBufferSystem()
    {
        _events = Enumerable.Range(1, 4).SelectMany(i => new[] { i, i + 10 })
            .ToDictionary(k => k, k => (AbstractEvent)new Event(k <= 4 ? $"a{k}" : $"b{k - 10}",
                k <= 4 ? Controllability.Controllable : Controllability.Uncontrollable));
        AbstractEvent A(int i) => _events[i];
        AbstractEvent B(int i) => _events[i + 10];

        var machines = Enumerable.Range(1, 4).Select(i =>
        {
            var idle = new ExpandedState("I", 0, Marking.Marked);
            var working = new ExpandedState("W", 1);
            return new DFA(new Transition[] { (idle, A(i), working), (working, B(i), idle) }, idle, $"M{i}");
        }).ToArray();

        var empty = new ExpandedState("E", 0, Marking.Marked);
        var full = new ExpandedState("F", 0);
        var b1 = new DFA(new Transition[] { (empty, B(1), full), (full, A(3), empty) }, empty, "B1");

        var levels = Enumerable.Range(0, 3).Select(k => new ExpandedState(k.ToString(System.Globalization.CultureInfo.InvariantCulture),
            0, k == 0 ? Marking.Marked : Marking.Unmarked)).ToArray();
        var b2Transitions = new List<Transition>();
        for (int k = 0; k < 2; k++)
        {
            b2Transitions.Add(new Transition(levels[k], B(2), levels[k + 1]));
            b2Transitions.Add(new Transition(levels[k], B(3), levels[k + 1]));
            b2Transitions.Add(new Transition(levels[k + 1], A(4), levels[k]));
        }
        var b2 = new DFA(b2Transitions, levels[0], "B2");

        Plants = machines;
        Specifications = [b1, b2];
        Events = _events.OrderBy(p => p.Key).Select(p => p.Value).ToList();

        _supervisor = new Lazy<DFA>(() => DFA.MonolithicSupervisor(Plants, Specifications, true));
        _transitions = new Lazy<Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>>>(() =>
            Supervisor.Transitions.GroupBy(t => t.Origin)
                .ToDictionary(g => g.Key, g => g.ToDictionary(t => t.Trigger, t => t.Destination)));

        LocalSupervisors =
        [
            DFA.MonolithicSupervisor([machines[0], machines[2]], [b1], true),
            DFA.MonolithicSupervisor([machines[1], machines[2], machines[3]], [b2], true)
        ];
        _engine = new ModularSupervisorEngine(LocalSupervisors);
        InitialModularState = new ModularState(LocalSupervisors.Select(s => s.InitialState).ToArray());
    }

    /// <summary>Controllable event αi.</summary>
    public AbstractEvent Start(int i) => _events[i];

    /// <summary>Uncontrollable event βi.</summary>
    public AbstractEvent End(int i) => _events[i + 10];

    /// <inheritdoc/>
    public DFA Supervisor => _supervisor.Value;

    /// <inheritdoc/>
    public IEnumerable<AbstractEvent> Events { get; }

    /// <inheritdoc/>
    public Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> Transitions => _transitions.Value;

    /// <inheritdoc/>
    public int Depth => 8;

    /// <inheritdoc/>
    public Scheduler InitialScheduler => new(
        Events.Select(e => (e, e.IsControllable ? 0f : float.PositiveInfinity)),
        new[] { (Start(1), End(1), 3f), (Start(2), End(2), 4f), (Start(3), End(3), 2f), (Start(4), End(4), 5f) });

    /// <inheritdoc/>
    public AbstractState InitialState => Supervisor.InitialState;

    /// <inheritdoc/>
    public AbstractState TargetState => InitialState;

    /// <inheritdoc/>
    /// <remarks>Each finished part passes through M4 twice per batch unit, because B2 receives parts from both M2 and M3.</remarks>
    public Restriction InitialRestrition(int products) =>
        new(Events.Where(e => e.IsControllable).Select(e => (e, (uint)(e.Equals(Start(4)) ? 2 * products : products))));

    /// <inheritdoc/>
    public IReadOnlyList<DFA> Plants { get; }

    /// <inheritdoc/>
    public IReadOnlyList<DFA> Specifications { get; }

    /// <inheritdoc/>
    public IReadOnlyList<DFA> LocalSupervisors { get; }

    /// <inheritdoc/>
    public ModularState InitialModularState { get; }

    /// <inheritdoc/>
    public ModularState TargetModularState => InitialModularState;

    /// <inheritdoc/>
    public Restriction InitialModularRestriction(int products) => InitialRestrition(products);

    /// <inheritdoc/>
    public ISet<AbstractEvent> GetEnabledEvents(ModularState state) => _engine.GetEnabledEvents(state);

    /// <inheritdoc/>
    public bool TryTransition(ModularState state, AbstractEvent e, out ModularState? nextState) =>
        _engine.TryTransition(state, e, out nextState);

    /// <summary>Finds the global state whose components match the given aliases, e.g. "I", "I", "I", "W", "F", "1".</summary>
    public AbstractState FindState(params string[] aliases)
    {
        string wanted = string.Join("|", aliases);
        return Transitions.Keys.FirstOrDefault(s => s.ToString() == wanted)
            ?? throw new ArgumentException($"No state {wanted}.", nameof(aliases));
    }
}
