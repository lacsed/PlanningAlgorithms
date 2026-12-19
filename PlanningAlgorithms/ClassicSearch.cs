using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms;

internal enum ClassicMethod { HMM, PMT, PML }

/// <summary>Layered supervisor search shared by the sequence and result APIs.</summary>
internal static class ClassicSearch
{
    private sealed record Node(AbstractState State, Restriction Remaining, Scheduler? Clocks,
        ImmutableStack<AbstractEvent> Path, long Parallelism);

    internal static PlanningResult Solve(ClassicMethod method, ISchedulingProblem problem,
        Restriction restriction, int depth, PlanningOptions options)
    {
        var (sequence, elapsedMs, nodes) = Run(method, problem, restriction, depth, options);
        return PlanningHelper.BuildResult(method.ToString(), problem, sequence, elapsedMs, nodes, options,
            batchRestriction: restriction, autoCompleteUncontrollables: method == ClassicMethod.PML);
    }

    internal static (AbstractEvent[] Sequence, double ElapsedMs, long Nodes) Run(ClassicMethod method,
        ISchedulingProblem problem, Restriction restriction, int depth, PlanningOptions options)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(restriction);
        ArgumentOutOfRangeException.ThrowIfNegative(depth);
        var timer = Stopwatch.StartNew();
        var transitions = problem.Transitions;
        var alphabet = problem.Events.ToArray();
        var uncontrollables = alphabet.Where(e => !e.IsControllable).ToHashSet();
        var start = new Node(problem.InitialState, restriction,
            method == ClassicMethod.PML ? null : problem.InitialScheduler, ImmutableStack<AbstractEvent>.Empty, 0);
        var frontier = new Dictionary<AbstractState, List<Node>> { [start.State] = [start] };
        long nodes = 0;

        IEnumerable<Node> Expand(Node node)
        {
            if (!transitions.TryGetValue(node.State, out var outgoing)) yield break;
            var enabled = node.Remaining.Enabled;
            enabled.UnionWith(uncontrollables);
            enabled.IntersectWith(outgoing.Keys);
            if (node.Clocks is not null) enabled.IntersectWith(node.Clocks.Enabled);
            if (options.ControllableFirst && enabled.Any(e => e.IsControllable))
                enabled.ExceptWith(uncontrollables);

            foreach (var e in enabled)
            {
                var destination = outgoing[e];
                var remaining = e.IsControllable ? node.Remaining.Update(e) : node.Remaining;
                long score = method == ClassicMethod.HMM ? 0 : node.Parallelism + destination.ActiveTasks();
                yield return new Node(destination, remaining, node.Clocks?.Update(e), node.Path.Push(e), score);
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
            nodes += frontier.Values.Sum(group => (long)group.Count);
            var layer = frontier.Values.SelectMany(group => group);
            // Merge in input order so parallel workers cannot change the winner of a tie.
            IEnumerable<Node> successors = frontier.Count > options.ParallelThreshold
                ? layer.AsParallel().AsOrdered().SelectMany(Expand)
                : layer.SelectMany(Expand);
            var next = new Dictionary<AbstractState, List<Node>>(frontier.Count);
            foreach (var candidate in successors)
            {
                CheckBudget();
                if (!next.TryGetValue(candidate.State, out var group))
                    next.Add(candidate.State, [candidate]);
                else if (method == ClassicMethod.HMM)
                    RetainFastest(group, candidate, alphabet);
                else if (candidate.Parallelism > group[0].Parallelism)
                    group[0] = candidate;
            }
            frontier = next;
        }

        if (!frontier.TryGetValue(problem.TargetState, out var solutions))
            throw new InvalidOperationException($"{method} could not reach {problem.TargetState} in {depth} events.");

        var best = method == ClassicMethod.HMM ? solutions.MinBy(n => n.Clocks!.ElapsedTime)! : solutions[0];
        var sequence = best.Path.ToArray();
        Array.Reverse(sequence);
        return (sequence, timer.Elapsed.TotalMilliseconds, nodes);
    }

    // HMM keeps a separate minimum for each clock configuration at the same supervisor state.
    private static void RetainFastest(List<Node> group, Node candidate, AbstractEvent[] alphabet)
    {
        for (int i = 0; i < group.Count; i++)
        {
            var current = group[i].Clocks!;
            if (!alphabet.All(e => current[e] == candidate.Clocks![e])) continue;
            if (candidate.Clocks!.ElapsedTime < current.ElapsedTime) group[i] = candidate;
            return;
        }
        group.Add(candidate);
    }
}
