using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Schedule produced by timed sequence generation.</summary>
/// <param name="Sequence">Fired events in order, including uncontrollable completions.</param>
/// <param name="Decisions">State label and ranked enabled events with their values, for each decision point.</param>
/// <param name="Completed">Whether the batch was completed at the marked target.</param>
public sealed record TimedSequence(AbstractEvent[] Sequence,
    IReadOnlyList<(string State, (AbstractEvent Event, double Value)[] Ranking)> Decisions, bool Completed);

/// <summary>Timed Sequence Generation (thesis Algorithm 2) driven by action values of an SCT-MDP.</summary>
/// <remarks>
/// At each step the events enabled by the supervisor are ranked by action value. Walking down the ranking, the
/// first controllable event that is feasible (enabled by the clocks and still required by the batch) is fired,
/// unless an uncontrollable event ranks higher; in that case the search is truncated and the plant's next
/// uncontrollable event is awaited. If no ranked controllable event is feasible, the next uncontrollable event is
/// awaited as well.
/// </remarks>
public static class TimedSequenceGeneration
{

    /// <summary>Generates a timed sequence on the global supervisor.</summary>
    public static TimedSequence Generate(ISchedulingProblem problem, int products,
        Func<AbstractState, IReadOnlyList<(AbstractEvent Event, double Value)>> rank, int maxSteps = 1_000_000)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(rank);
        var table = problem.Transitions;
        Dictionary<AbstractEvent, AbstractState> Logical(AbstractState s) =>
            table.TryGetValue(s, out var row) ? row : [];
        return Run(problem.InitialState, problem.TargetState, problem.InitialScheduler,
            problem.InitialRestrition(products), Logical, (s, e) => table[s][e], s => s.IsMarked, rank, maxSteps);
    }

    /// <summary>Generates a timed sequence by synchronizing local supervisors, without a global supervisor.</summary>
    public static TimedSequence GenerateModular(IModularSchedulingProblem problem, int products,
        Func<ModularState, IReadOnlyList<(AbstractEvent Event, double Value)>> rank, int maxSteps = 1_000_000)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(rank);
        Dictionary<AbstractEvent, AbstractState> Logical(ModularState s) =>
            problem.GetEnabledEvents(s).ToDictionary(e => e, _ => (AbstractState)null!);
        ModularState Step(ModularState s, AbstractEvent e) =>
            problem.TryTransition(s, e, out var next) && next is not null
                ? next : throw new InvalidOperationException($"Event {e} is disabled.");
        return Run(problem.InitialModularState, problem.TargetModularState, problem.InitialScheduler,
            problem.InitialModularRestriction(products), Logical, Step, s => s.IsMarked, rank, maxSteps);
    }

    // Some problems also count uncontrollable events in the batch restriction; only controllable counts are consumed.
    private static bool ControllablesDone(Restriction remaining) =>
        remaining.Counts.All(pair => !pair.Key.IsControllable || pair.Value == 0);

    private static TimedSequence Run<TState>(TState initial, TState target, Scheduler scheduler, Restriction remaining,
        Func<TState, Dictionary<AbstractEvent, AbstractState>> logical, Func<TState, AbstractEvent, TState> step,
        Func<TState, bool> marked, Func<TState, IReadOnlyList<(AbstractEvent Event, double Value)>> rank, int maxSteps)
        where TState : class
    {
        var state = initial;
        var sequence = new List<AbstractEvent>();
        var decisions = new List<(string, (AbstractEvent, double)[])>();
        for (int k = 0; k < maxSteps; k++)
        {
            if (ControllablesDone(remaining) && state.Equals(target) && marked(state))
                return new TimedSequence(sequence.ToArray(), decisions, true);
            var enabled = logical(state);
            if (enabled.Count == 0) break;

            var ranking = rank(state).Where(r => enabled.ContainsKey(r.Event)).ToArray();
            decisions.Add((state.ToString() ?? string.Empty, ranking));
            var timed = scheduler.Enabled;

            AbstractEvent? chosen = null;
            foreach (var (e, _) in ranking)
            {
                if (!e.IsControllable) break; // dynamic truncation: wait for the plant
                if (timed.Contains(e) && remaining.CanFire(e)) { chosen = e; break; }
            }

            chosen ??= enabled.Keys.Where(e => !e.IsControllable && timed.Contains(e))
                .OrderBy(e => scheduler[e]).ThenBy(e => e.ToString(), StringComparer.Ordinal).FirstOrDefault();
            if (chosen is null) break;

            sequence.Add(chosen);
            state = step(state, chosen);
            scheduler = scheduler.Update(chosen);
            if (chosen.IsControllable) remaining = remaining.Update(chosen);
        }
        return new TimedSequence(sequence.ToArray(), decisions, false);
    }
}
