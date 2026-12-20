using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Daniel's local modular MDP heuristic (MVI-LM / TSG-LM, thesis Section 4.5), for comparison only.</summary>
/// <remarks>
/// Each local supervisor is augmented by the inverse projection to the global alphabet (self-loops for foreign
/// events), its active-task reward is divided by the number of supervisors that contain each component, and MVI
/// is solved locally. Online, the enabled events of the intersection are ranked by the sum of local action values.
/// </remarks>
public sealed class LocalModularAdditivePolicy
{
    private readonly IModularSchedulingProblem _problem;
    private readonly SctMdpModel[] _models;
    private readonly MviSolution[] _solutions;
    private readonly Dictionary<AbstractEvent, int>[] _eventIds;

    /// <summary>Builds the augmented local MDPs and solves each one.</summary>
    public LocalModularAdditivePolicy(IModularSchedulingProblem problem, double gamma = ModifiedValueIterationSolver.DefaultGamma,
        double tolerance = 1e-12)
    {
        _problem = problem ?? throw new ArgumentNullException(nameof(problem));
        var locals = problem.LocalSupervisors;
        var all = problem.Events.Concat(locals.SelectMany(l => l.Events)).Distinct().ToList();

        // Weight of each component: number of local supervisors that contain it (shared initial state object).
        var owners = ComponentWeights(locals);

        _models = new SctMdpModel[locals.Count];
        _solutions = new MviSolution[locals.Count];
        _eventIds = new Dictionary<AbstractEvent, int>[locals.Count];
        for (int i = 0; i < locals.Count; i++)
        {
            _models[i] = SctMdpModel.FromSystem(new AugmentedLocalSystem(locals[i], all, owners[i]));
            _solutions[i] = ModifiedValueIterationSolver.Solve(_models[i], gamma, tolerance);
            _eventIds[i] = _models[i].Events.Select((e, k) => (e, k)).ToDictionary(p => p.e, p => p.k);
        }
    }

    /// <summary>Sum of local action values for every event enabled by all local supervisors, ranked.</summary>
    public (AbstractEvent Event, double Value)[] RankedEvents(ModularState state)
    {
        var parts = state.ComponentStates;
        var enabled = _problem.GetEnabledEvents(state);
        var result = new List<(AbstractEvent, double)>();
        foreach (var e in enabled)
        {
            double sum = 0;
            for (int i = 0; i < parts.Length; i++)
            {
                if (!_models[i].TryGetIndex(parts[i], out int x)) continue;
                int id = _eventIds[i][e];
                double? q = e.IsControllable ? _solutions[i].ControllableValue(x, id) : _solutions[i].UncontrollableValue(x);
                // Foreign self-loops are present in the augmented supervisor, so the value exists.
                sum += q ?? 0;
            }
            result.Add((e, sum));
        }
        return result.OrderByDescending(p => p.Item2).ThenBy(p => p.Item1.ToString(), StringComparer.Ordinal).ToArray();
    }

    // weights[i][j]: number of local supervisors that contain component position j of supervisor i.
    private static int[][] ComponentWeights(IReadOnlyList<DeterministicFiniteAutomaton> locals)
    {
        var initials = locals.Select(l => l.InitialState is AbstractCompoundState c
            ? c.S.ToArray() : [l.InitialState]).ToArray();
        return initials.Select((parts, i) => parts.Select(part => Enumerable.Range(0, locals.Count)
            .Count(k => initials[k].Any(other => ReferenceEquals(other, part)))).ToArray()).ToArray();
    }

    private sealed class AugmentedLocalSystem : ILogicalSystem
    {
        private readonly DeterministicFiniteAutomaton _local;
        private readonly int[] _weights;

        public AugmentedLocalSystem(DeterministicFiniteAutomaton local, List<AbstractEvent> all,
            int[] weights)
        {
            _local = local;
            Events = all;
            _weights = weights;
        }

        public IReadOnlyList<AbstractEvent> Events { get; }
        public object InitialState => _local.InitialState;

        public IEnumerable<(object State, double Reward, IReadOnlyList<(AbstractEvent Event, object Next)> Transitions)> Explore()
        {
            var table = _local.Transitions.GroupBy(t => t.Origin).ToDictionary(g => g.Key, g => g.ToList());
            var alphabet = _local.Events.ToHashSet();
            var seen = new HashSet<AbstractState> { _local.InitialState };
            var stack = new Stack<AbstractState>();
            stack.Push(_local.InitialState);
            while (stack.Count > 0)
            {
                var s = stack.Pop();
                var row = new List<(AbstractEvent, object)>();
                if (table.TryGetValue(s, out var outgoing))
                    foreach (var t in outgoing)
                    {
                        row.Add((t.Trigger, t.Destination));
                        if (seen.Add(t.Destination)) stack.Push(t.Destination);
                    }
                foreach (var e in Events)
                    if (!alphabet.Contains(e)) row.Add((e, s));
                yield return (s, WeightedReward(s), row);
            }
        }

        private double WeightedReward(AbstractState state)
        {
            if (state is not AbstractCompoundState compound) return state.ActiveTasks();
            var parts = compound.S.ToArray();
            double sum = 0;
            for (int j = 0; j < parts.Length; j++)
                sum += parts[j].ActiveTasks() / (double)Math.Max(1, j < _weights.Length ? _weights[j] : 1);
            return sum;
        }
    }
}
