using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Stochastic;

/// <summary>Actual times on the combined schedule, including subsequent interruptions.</summary>
public sealed record DemandArrivalMetrics(string Label, float ArrivalTime, double NewDemandWeight,
    float NewDemandCompletionTime, int PrefixLength)
{
    /// <summary>Time from release to completion of this order.</summary>
    public float ResponseTime => NewDemandCompletionTime - ArrivalTime;
}

/// <summary>Release-aware schedule. The two scalar arrival statistics describe the last release,
/// or zero when no orders arrived. EventTimes includes waits not expressible by event labels.</summary>
public sealed record DynamicReplanResult(AbstractEvent[] CombinedSequence, float TotalMakespan,
    float NewDemandCompletionTime, float ArrivalTime, bool IsValid,
    IReadOnlyList<DemandArrivalMetrics> ArrivalMetrics, IReadOnlyList<float> EventTimes);

/// <summary>Online rescheduling for stochastic order arrivals (SBAI 2019), using nominal durations.</summary>
public sealed class DynamicDemandReplanner
{
    // Each order has a projection on the supervisor. For example, a part already in the second
    // machine cannot be credited to a newly arrived order just because their labels coincide.
    private sealed record Order(AbstractState State, Restriction Remaining, float LastFiring);

    private sealed record Node(AbstractState State, Scheduler Clocks, Order[] Orders,
        ImmutableDictionary<AbstractEvent, int> Pending, Node? Parent = null, AbstractEvent? Event = null)
    {
        public int Length { get; } = (Parent?.Length ?? 0) + (Event is null ? 0 : 1);
    }

    /// <summary>Executes the given explicit plan until the first release, then repeatedly replaces
    /// only its unexecuted suffix. Releases precede controllable starts at the same timestamp.</summary>
    /// <remarks>Counts come from the scenario, not PlanningOptions.Products. Simultaneous orders
    /// are optimized together. MaxTimeMs bounds the combined search across all releases.</remarks>
    public DynamicReplanResult Replan(ISchedulingProblem problem, IReadOnlyList<AbstractEvent> currentPlan,
        StochasticDemandScenario scenario, PlanningOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(problem);
        ArgumentNullException.ThrowIfNull(currentPlan);
        ArgumentNullException.ThrowIfNull(scenario);
        var total = scenario.TotalDemand();
        var arrivals = scenario.Arrivals;
        var clock = problem.InitialScheduler;
        var timer = Stopwatch.StartNew();
        var rows = problem.Transitions;
        var ends = clock.TimeTable.ToDictionary(p => p.Key,
            p => p.Value.Where(t => !t.end.IsControllable).Select(t => t.end).ToArray());
        Order NewOrder(Restriction demand, float release) => new(problem.InitialState,
            new Restriction(demand.Counts.Where(p => p.Key.IsControllable).ToDictionary()), release);
        var plan = new Node(problem.InitialState, clock, [NewOrder(scenario.BaseRestriction, clock.ElapsedTime)],
            ImmutableDictionary<AbstractEvent, int>.Empty);
        var firstRelease = arrivals.Count == 0 ? float.PositiveInfinity : arrivals[0].ArrivalTime;
        foreach (var e in currentPlan)
        {
            if (plan.Clocks.ElapsedTime >= firstRelease) break;
            if (!rows.TryGetValue(plan.State, out var row) || !row.TryGetValue(e, out var next) ||
                !plan.Clocks.IsEnabled(e) || (e.IsControllable && !plan.Orders[0].Remaining.CanFire(e)))
                throw new ArgumentException("Infeasible current plan prefix.", nameof(currentPlan));
            if (plan.Clocks.ElapsedTime + plan.Clocks[e] >= firstRelease) break;
            plan = Fire(plan, e, next, 0, next);
        }

        var prefixes = new int[arrivals.Count];
        for (int i = 0; i < arrivals.Count;)
        {
            float release = arrivals[i].ArrivalTime;
            // The search returned a complete tentative path. Commit exactly the prefix before t.
            while (plan.Event is not null && plan.Clocks.ElapsedTime >= release) plan = plan.Parent!;
            var orders = plan.Orders.ToList();
            do
            {
                prefixes[i] = plan.Length;
                orders.Add(NewOrder(arrivals[i].AdditionalDemand, release));
                i++;
            } while (i < arrivals.Count && arrivals[i].ArrivalTime == release);

            var root = new Node(plan.State, AtRelease(plan.Clocks, release), orders.ToArray(), plan.Pending, plan);
            // A restriction may specify only part of a recipe. In that case the aggregate can
            // be feasible even though the individual words cannot each run from idle in isolation.
            plan = Search(root, projectOrders: true) ?? Search(root, projectOrders: false)
                ?? throw new InvalidOperationException($"No feasible continuation at time {release}.");
        }

        var events = new AbstractEvent[plan.Length];
        var times = new float[plan.Length];
        for (var node = plan; node is not null; node = node.Parent)
        {
            if (node.Event is null) continue;
            events[node.Length - 1] = node.Event;
            times[node.Length - 1] = node.Clocks.ElapsedTime;
        }
        var metrics = arrivals.Select((a, index) => new DemandArrivalMetrics(a.Label, a.ArrivalTime,
            a.NewDemandWeight, plan.Orders[index + 1].LastFiring, prefixes[index])).ToArray();
        // The validator has no release/wait symbol. Timing was checked against the actual
        // release-adjusted clocks at each firing; check the full structural and count constraints here.
        var validation = SequenceValidator.Validate(problem, events, batchRestriction: total);
        return new(events, plan.Clocks.ElapsedTime, metrics.LastOrDefault()?.NewDemandCompletionTime ?? 0,
            metrics.LastOrDefault()?.ArrivalTime ?? 0, validation.IsValid, metrics, times);

        Node Fire(Node from, AbstractEvent e, AbstractState next, int owner, AbstractState local)
        {
            var clocks = from.Clocks.Update(e);
            var orders = (Order[])from.Orders.Clone();
            var remaining = orders[owner].Remaining;
            orders[owner] = new(local, e.IsControllable ? remaining.Update(e) : remaining, clocks.ElapsedTime);
            var pending = from.Pending.Remove(e);
            if (ends.TryGetValue(e, out var triggers))
                foreach (var end in triggers) pending = pending.SetItem(end, owner);
            return new(next, clocks, orders, pending, from, e);
        }

        Node? Search(Node root, bool projectOrders)
        {
            // Minimize the mean of (1-w)*makespan + w*completion for outstanding arrivals.
            // For unfinished work, current time is a lower bound on both terms.
            var active = Enumerable.Range(1, root.Orders.Length - 1).Where(j => !Done(root, j)).ToArray();
            bool Done(Node n, int j) => n.Orders[j].Remaining.IsEmpty && !n.Pending.ContainsValue(j);
            double Score(Node n)
            {
                double now = n.Clocks.ElapsedTime;
                if (active.Length == 0) return now;
                double saving = 0;
                foreach (int j in active)
                    if (Done(n, j)) saving += arrivals[j - 1].NewDemandWeight * (now - n.Orders[j].LastFiring);
                return now - saving / active.Length;
            }

            Node? best = null;
            Node[] layer = [root];
            var visited = new HashSet<Node>(Configuration.Instance);
            while (layer.Length != 0)
            {
                var candidates = new Dictionary<Node, Node>(Configuration.Instance);
                foreach (var n in layer)
                {
                    if (options?.MaxTimeMs is int limit && timer.ElapsedMilliseconds >= limit)
                        throw new TimeoutException($"Demand replanning exceeded its budget of {limit} ms.");
                    if (!visited.Add(n) || (best is not null && Score(n) > Score(best))) continue;
                    if (n.State.Equals(problem.TargetState) && n.Orders.All(o => o.Remaining.IsEmpty) &&
                        n.Pending.IsEmpty && (!projectOrders || n.Orders.All(o => o.State.Equals(problem.TargetState))))
                    {
                        if (best is null || Score(n) < Score(best) ||
                            (Score(n) == Score(best) && n.Clocks.ElapsedTime < best.Clocks.ElapsedTime)) best = n;
                        continue;
                    }
                    if (!rows.TryGetValue(n.State, out var row)) continue;
                    foreach (var (e, dest) in row)
                    {
                        if (!n.Clocks.IsEnabled(e)) continue;
                        for (int j = 0; j < n.Orders.Length; j++)
                        {
                            var order = n.Orders[j];
                            if (e.IsControllable ? !order.Remaining.CanFire(e) : n.Pending.GetValueOrDefault(e) != j)
                                continue;
                            var local = order.State;
                            if (projectOrders && (!rows.TryGetValue(local, out var localRow) ||
                                !localRow.TryGetValue(e, out local))) continue;
                            var child = Fire(n, e, dest, j, local);
                            if (!candidates.TryGetValue(child, out var old) || Score(child) < Score(old))
                                candidates[child] = child;
                        }
                    }
                }
                // Bound branching on large product mixes, retaining both early completions and
                // paths that have advanced the higher-priority orders on a tie.
                layer = candidates.Values.OrderBy(Score).ThenBy(n => n.Clocks.ElapsedTime)
                    .ThenBy(n => active.Sum(j => arrivals[j - 1].NewDemandWeight * n.Orders[j].Remaining.TotalRemaining))
                    .Take(128).ToArray();
            }
            return best;
        }
    }

    private static Scheduler AtRelease(Scheduler clocks, float time)
    {
        float delay = time - clocks.ElapsedTime;
        if (delay < 0 || clocks.ActiveClocks.Any(p => !p.Key.IsControllable && clocks.ElapsedTime + p.Value < time))
            throw new InvalidOperationException("The plan cannot wait past an uncontrollable deadline.");
        if (delay == 0) return clocks;
        return new Scheduler(clocks.ActiveClocks.Select(p => (p.Key, Math.Max(0, p.Value - delay))),
            clocks.TimeTable.SelectMany(p => p.Value.Select(t => (p.Key, t.end, t.dt))), time);
    }

    private sealed class Configuration : IEqualityComparer<Node>
    {
        internal static readonly Configuration Instance = new();

        public bool Equals(Node? a, Node? b)
        {
            if (ReferenceEquals(a, b)) return true;
            if (a is null || b is null || !a.State.Equals(b.State) || !a.Clocks.ClocksEqual(b.Clocks) ||
                a.Pending.Count != b.Pending.Count) return false;
            foreach (var (e, j) in a.Pending)
                if (b.Pending.GetValueOrDefault(e, -1) != j) return false;
            for (int i = 0; i < a.Orders.Length; i++)
            {
                var x = a.Orders[i];
                var y = b.Orders[i];
                if (!x.State.Equals(y.State)) return false;
                foreach (var (e, count) in x.Remaining.Counts)
                    if (count != y.Remaining[e]) return false;
            }
            return true;
        }

        public int GetHashCode(Node n)
        {
            var hash = new HashCode();
            hash.Add(n.State);
            hash.Add(n.Clocks.GetClockHash());
            foreach (var order in n.Orders)
            {
                hash.Add(order.State);
                foreach (var count in order.Remaining.Counts.Values) hash.Add(count);
            }
            return hash.ToHashCode();
        }
    }
}
