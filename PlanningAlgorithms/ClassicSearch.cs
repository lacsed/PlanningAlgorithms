using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms;

internal enum ClassicMethod { HMM, PMT, PML }

/// <summary>Layered supervisor search shared by the sequence and result APIs.</summary>
internal static class ClassicSearch
{
    private sealed record Node<T>(T State, Restriction Remaining, Scheduler? Clocks,
        ImmutableStack<AbstractEvent> Path, long Parallelism);

    // Alves, Pena & Takahashi (2021), Algorithms 1 and 2: depth is implicit in the layer.
    // PMT/PML keep one label per state; HMM distinguishes (state, clock configuration).
    private sealed class StateLabels<T>(Node<T> first)
    {
        internal List<Node<T>> Ordered { get; } = [first];
        private Dictionary<Scheduler, int>? _clockIndex;

        internal void RetainFastest(Node<T> candidate)
        {
            // Allocate a clock index only when two paths meet. Replacements keep their original slot.
            _clockIndex ??= new(HmmAlgorithm.ClockComparer) { [Ordered[0].Clocks!] = 0 };
            var clocks = candidate.Clocks!;
            ref int slot = ref CollectionsMarshal.GetValueRefOrAddDefault(_clockIndex, clocks, out bool found);
            if (!found)
            {
                slot = Ordered.Count;
                Ordered.Add(candidate);
            }
            else if (clocks.ElapsedTime < Ordered[slot].Clocks!.ElapsedTime)
                Ordered[slot] = candidate;
        }
    }

    internal static PlanningResult Solve(ClassicMethod method, ISchedulingProblem problem, PlanningOptions options)
    {
        if (options.UseModularSupervisors && problem is IModularSchedulingProblem modular && options.ProductBatch is null)
        {
            int products = options.Products;
            ArgumentOutOfRangeException.ThrowIfNegative(products);
            return Solve(method, problem, modular.InitialModularRestriction(products), checked(modular.Depth * products), options);
        }

        var (restriction, depth) = PlanningHelper.ResolveBatch(problem, options);
        return Solve(method, problem, restriction, depth, options);
    }

    internal static PlanningResult Solve(ClassicMethod method, ISchedulingProblem problem,
        Restriction restriction, int depth, PlanningOptions options)
    {
        var (sequence, elapsedMs, nodes) = Run(method, problem, restriction, depth, options);
        var modular = options.UseModularSupervisors ? problem as IModularSchedulingProblem : null;
        var metadata = new Dictionary<string, object> { ["UsedModularSupervisors"] = modular is not null };
        string name = method.ToString();
        bool complete = method == ClassicMethod.PML;
        if (modular is null)
            return PlanningHelper.BuildResult(name, problem, sequence, elapsedMs, nodes, options, metadata,
                batchRestriction: restriction, autoCompleteUncontrollables: complete);

        // Replay and validate the actual firings locally, including PML and sampled completions.
        var trace = TimedSequenceSimulator.SimulateModular(modular, sequence, energyProfile: options.EnergyProfile,
            durationModel: options.DurationModel, rng: new Random(options.Seed), autoCompleteUncontrollables: complete);
        var events = trace.Steps.Select(step => step.Event).ToArray();
        var validation = options.ValidateResult
            ? SequenceValidator.ValidateModular(modular, events, batchRestriction: restriction,
                checkTiming: options.DurationModel is null or DeterministicDurationModel)
            : null;
        var metrics = ScheduleMetricsCalculator.Compute(name, trace, validation, elapsedMs);
        return new PlanningResult(name, events, trace.Makespan, trace.TotalEnergy, elapsedMs, nodes,
            metrics, validation, trace, metadata);
    }

    internal static (AbstractEvent[] Sequence, double ElapsedMs, long Nodes) Run(ClassicMethod method,
        ISchedulingProblem problem, Restriction restriction, int depth, PlanningOptions options)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(restriction);
        ArgumentOutOfRangeException.ThrowIfNegative(depth);
        var timer = Stopwatch.StartNew();
        if (options.UseModularSupervisors && problem is IModularSchedulingProblem modular)
        {
            // Go through the problem's engine so model-specific vetoes (e.g. circular waits) apply.
            return Search(method, restriction, depth, options, timer, modular.InitialModularState,
                modular.TargetModularState, modular.Events, method == ClassicMethod.PML ? null : modular.InitialScheduler,
                (state, e) => modular.TryTransition(state, e, out var next) ? next : null, state => state.ActiveTasks);
        }

        var transitions = problem.Transitions;
        return Search(method, restriction, depth, options, timer, problem.InitialState,
            problem.TargetState, problem.Events, method == ClassicMethod.PML ? null : problem.InitialScheduler,
            (state, e) => transitions.GetValueOrDefault(state)?.GetValueOrDefault(e), state => state.ActiveTasks());
    }

    private static (AbstractEvent[] Sequence, double ElapsedMs, long Nodes) Search<T>(ClassicMethod method,
        Restriction restriction, int depth, PlanningOptions options, Stopwatch timer, T initial, T target,
        IEnumerable<AbstractEvent> events, Scheduler? initialClocks, Func<T, AbstractEvent, T?> transition,
        Func<T, uint> activeTasks) where T : class
    {
        var completions = events.Where(e => !e.IsControllable).Distinct().ToArray();
        var start = new Node<T>(initial, restriction, initialClocks, ImmutableStack<AbstractEvent>.Empty, 0);
        var frontier = new Dictionary<T, StateLabels<T>> { [initial] = new(start) };
        long nodes = 0;

        IEnumerable<Node<T>> Expand(Node<T> node)
        {
            // Preserve batch order for starts and alphabet order for tied completions.
            bool hasStart = false;
            foreach (var (e, count) in node.Remaining.Counts)
            {
                if (count == 0 || !e.IsControllable || node.Clocks?.IsEnabled(e) == false) continue;
                if (transition(node.State, e) is not { } next) continue;
                hasStart = true;
                yield return Advance(next, e, node.Remaining.Update(e));
            }
            if (hasStart && options.ControllableFirst) yield break;
            foreach (var e in completions)
            {
                if (node.Clocks?.IsEnabled(e) == false) continue;
                if (transition(node.State, e) is { } next) yield return Advance(next, e, node.Remaining);
            }

            Node<T> Advance(T next, AbstractEvent e, Restriction remaining)
            {
                long score = method == ClassicMethod.HMM ? 0 : node.Parallelism + activeTasks(next);
                return new(next, remaining, node.Clocks?.Update(e), node.Path.Push(e), score);
            }
        }

        void CheckBudget()
        {
            if (options.MaxTimeMs is int limit && timer.ElapsedMilliseconds >= limit)
                throw new TimeoutException($"{method} exceeded its search budget of {limit} ms.");
        }

        for (int step = 0; step < depth && frontier.Count > 0; step++)
        {
            CheckBudget();
            nodes += frontier.Values.Sum(group => (long)group.Ordered.Count);
            var layer = frontier.Values.SelectMany(group => group.Ordered);
            // Merge in input order so parallel workers cannot change the winner of a tie.
            IEnumerable<Node<T>> successors = frontier.Count > options.ParallelThreshold
                ? layer.AsParallel().AsOrdered().SelectMany(Expand)
                : layer.SelectMany(Expand);
            var next = new Dictionary<T, StateLabels<T>>(frontier.Count);
            foreach (var candidate in successors)
            {
                CheckBudget();
                if (!next.TryGetValue(candidate.State, out var group))
                    next.Add(candidate.State, new(candidate));
                else if (method == ClassicMethod.HMM)
                    group.RetainFastest(candidate);
                else if (candidate.Parallelism > group.Ordered[0].Parallelism)
                    group.Ordered[0] = candidate;
            }
            frontier = next;
        }

        if (!frontier.TryGetValue(target, out var solutions))
            throw new InvalidOperationException($"{method} could not reach {target} in {depth} events.");

        var best = method == ClassicMethod.HMM
            ? solutions.Ordered.MinBy(n => n.Clocks!.ElapsedTime)! : solutions.Ordered[0];
        var sequence = best.Path.ToArray();
        Array.Reverse(sequence);
        return (sequence, timer.Elapsed.TotalMilliseconds, nodes);
    }

}
