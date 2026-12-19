using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using PlanningAlgorithms.Core;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

internal sealed record Schedule(AbstractEvent[] Sequence, float Makespan)
{
    internal AbstractEvent[] Starts => PlanningHelper.ExtractControllable(Sequence);
}

internal enum Dispatch { Available, LookAhead, Ordered }

/// <summary>Legal sequence generator and evaluator. Only the graph, initial clocks and
/// search budget are shared; each rollout owns its remaining occurrences and random stream.</summary>
internal sealed class LsgeEvaluator
{
    internal readonly record struct Batch(Restriction Order, int Depth);
    private readonly record struct Edge(AbstractEvent Event, object Next);
    private readonly ConcurrentDictionary<object, Edge[]> _rows = new();
    private readonly ISchedulingProblem _problem;
    private readonly IModularSchedulingProblem? _local;
    private readonly object _initial, _target;
    private readonly Scheduler _clock;
    private readonly Stopwatch _timer = Stopwatch.StartNew();
    private long _nodes;

    internal PlanningOptions Options { get; }
    internal Batch Demand { get; }
    internal int? RemainingMs => Options.MaxTimeMs - (int)_timer.ElapsedMilliseconds;

    internal LsgeEvaluator(ISchedulingProblem problem, PlanningOptions options)
    {
        ArgumentNullException.ThrowIfNull(problem);
        Options = options;
        _problem = problem;
        _local = options.UseModularSupervisors ? problem as IModularSchedulingProblem : null;
        Demand = Resolve(options.Products, options.ProductBatch);
        CheckBudget();
        _initial = _local is null ? problem.InitialState : _local.InitialModularState;
        _target = _local is null ? problem.TargetState : _local.TargetModularState;
        _clock = _local?.InitialScheduler ?? problem.InitialScheduler;
    }

    internal Batch Resolve(int products, IReadOnlyDictionary<string, int>? mix)
    {
        if (_local is not null && mix is null)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(products);
            return new(_local.InitialModularRestriction(products), checked(products * _local.Depth));
        }
        var (order, depth) = PlanningHelper.ResolveBatch(_problem, new() { Products = products, ProductBatch = mix });
        return new(order, depth);
    }

    internal void Count(long nodes) => Interlocked.Add(ref _nodes, nodes);

    internal void CheckBudget()
    {
        if (RemainingMs <= 0) throw new TimeoutException($"Search exceeded {Options.MaxTimeMs} ms.");
    }

    // Cache only visited rows. In local mode never touch the monolithic supervisor, even on replay.
    private Edge[] Row(object state)
    {
        if (_rows.TryGetValue(state, out var row)) return row;
        var edges = new List<Edge>();
        if (_local is not null)
        {
            foreach (var e in _local.Events)
                if (_local.TryTransition((ModularState)state, e, out var next) && next is not null)
                    edges.Add(new(e, next));
        }
        else if (_problem.Transitions.TryGetValue((AbstractState)state, out var transitions))
            foreach (var (e, next) in transitions) edges.Add(new(e, next));
        return _rows.GetOrAdd(state, edges.OrderBy(x => x.Event.ToString(), StringComparer.Ordinal).ToArray());
    }

    // The queue of unconsumed positions is also the restriction. Drop surplus occurrences,
    // append missing ones at lowest priority, and keep repeated starts distinct.
    private static Dictionary<AbstractEvent, Queue<int>> Ranks(Batch batch, AbstractEvent[] word)
    {
        var ranks = new Dictionary<AbstractEvent, Queue<int>>();
        foreach (var (e, count) in batch.Order.Counts)
            if (e.IsControllable && count > 0) ranks.Add(e, new(checked((int)count)));
        int position = 0;
        foreach (var e in word)
            if (ranks.TryGetValue(e, out var queue) && queue.Count < batch.Order[e]) queue.Enqueue(position++);
        foreach (var (e, queue) in ranks)
            while (queue.Count < batch.Order[e]) queue.Enqueue(position++);
        return ranks;
    }

    private bool ShouldWait(Dispatch mode, Scheduler clock, Edge completion, int rank,
        Dictionary<AbstractEvent, Queue<int>> ranks)
    {
        // Expose simultaneous releases before arbitrating between newly available starts.
        float delay = clock[completion.Event];
        if (delay == 0) return true;
        if (mode == Dispatch.Available || rank == 0) return false;
        if (mode == Dispatch.Ordered)
        {
            foreach (var queue in ranks.Values)
                if (queue.TryPeek(out int index) && index < rank) return true;
        }
        else
        {
            // Look one release ahead: a command can be blocked by both state and clock.
            foreach (var edge in Row(completion.Next))
                if (ranks.TryGetValue(edge.Event, out var q) && q.TryPeek(out int index) &&
                    index < rank && clock[edge.Event] <= delay) return true;
        }
        return false;
    }

    /// <summary>Repair a proposed order (or explicit word), including dead ends caused by
    /// earlier dispatch decisions. Infeasible orders cannot yield a partial schedule.</summary>
    internal Schedule Repair(Batch batch, AbstractEvent[] word, Dispatch dispatch = Dispatch.Ordered) =>
        Evaluate(batch, word, dispatch, exhaustive: true)
        ?? throw new InvalidOperationException("No legal timed sequence satisfies the requested production order.");

    // Speculative moves can be discarded on a dead end. For a required solution, explore
    // the remaining legal branches depth first. Prefix replay restores sampled clocks exactly.
    internal Schedule? Evaluate(Batch batch, AbstractEvent[] word, Dispatch dispatch, bool exhaustive = false)
    {
        CheckBudget();
        var alternatives = exhaustive ? new Stack<(int Step, Edge Edge)>() : null;
        var path = new AbstractEvent[batch.Depth];
        int prefix = 0;
        bool explicitWord = word.Length == batch.Depth && word.Any(e => !e.IsControllable);
        do
        {
            var ranks = Ranks(batch, word);
            int remaining = ranks.Values.Sum(q => q.Count);
            var state = _initial;
            var clock = _clock;
            var rng = Options.DurationModel is null ? null : new Random(Options.Seed);
            int step = 0;
            for (; step < path.Length; step++)
            {
                if ((step & 63) == 0) CheckBudget();
                var row = Row(state);
                Edge? start = null, completion = null, requested = null;
                int rank = int.MaxValue;
                var preferred = step < prefix ? path[step] : explicitWord ? word[step] : null;
                foreach (var edge in row)
                {
                    var e = edge.Event;
                    if (!clock.IsEnabled(e)) continue;
                    if (e.IsControllable)
                    {
                        if (!ranks.TryGetValue(e, out var q) || !q.TryPeek(out int index)) continue;
                        // An enabled command can itself consume time. In non-delay mode
                        // dispatch ready work before advancing to a future start.
                        int byTime = dispatch == Dispatch.Available && start is { } current
                            ? clock[e].CompareTo(clock[current.Event]) : 0;
                        if (byTime < 0 || byTime == 0 && index < rank) (start, rank) = (edge, index);
                    }
                    else completion ??= edge;
                    if (e == preferred) requested = edge;
                }

                var choice = requested ?? start ?? completion;
                if (choice is null) break;
                if (requested is null && completion is { } deadline && start is not null &&
                    ShouldWait(dispatch, clock, deadline, rank, ranks)) choice = deadline;

                if (alternatives is not null && step >= prefix)
                    foreach (var edge in row)
                        if (edge.Event != choice.Value.Event && clock.IsEnabled(edge.Event) &&
                            (!edge.Event.IsControllable || ranks.TryGetValue(edge.Event, out var q) && q.Count > 0))
                            alternatives.Push((step, edge));

                var fired = path[step] = choice.Value.Event;
                if (fired.IsControllable)
                {
                    ranks[fired].Dequeue();
                    remaining--;
                }
                state = choice.Value.Next;
                clock = rng is null ? clock.Update(fired) : clock.Update(fired, Options.DurationModel!, rng);
            }
            Count(step);
            if (step == batch.Depth && remaining == 0 && state.Equals(_target) &&
                state is AbstractState { IsMarked: true } or ModularState { IsMarked: true } &&
                float.IsFinite(clock.ElapsedTime)) return new(path, clock.ElapsedTime);
            if (alternatives is null || !alternatives.TryPop(out var branch)) return null;
            path[branch.Step] = branch.Edge.Event;
            prefix = branch.Step + 1;
        } while (true);
    }

    internal PlanningResult Result(string name, Schedule schedule, Dictionary<string, object> metadata)
    {
        var elapsed = _timer.Elapsed.TotalMilliseconds;
        metadata["UsedModularSupervisors"] = _local is not null;
        bool nominal = Options.DurationModel is null or DeterministicDurationModel;
        var word = schedule.Sequence;
        SimulationTrace trace;
        if (!nominal)
        {
            // Sampled simulation normally redispatches starts ASAP. Restrict it to one
            // legal outgoing edge per visit so it reproduces deliberate waits and ties.
            trace = TimedSequenceSimulator.Simulate(new ReplayPath(this, word), word,
                Options.EnergyProfile ?? (_problem as IEnergyAwareProblem)?.EnergyProfile,
                (_problem as IResourceMappedProblem)?.ResourceMap, Options.DurationModel, new Random(Options.Seed))
                with { ProblemName = _problem.GetType().Name };
        }
        else trace = _local is null
            ? TimedSequenceSimulator.Simulate(_problem, word, Options.EnergyProfile)
            : TimedSequenceSimulator.SimulateModular(_local, word, Options.EnergyProfile);

        var validation = !Options.ValidateResult ? null : _local is null
            ? SequenceValidator.Validate(_problem, word, batchRestriction: Demand.Order, checkTiming: nominal)
            : SequenceValidator.ValidateModular(_local, word, batchRestriction: Demand.Order, checkTiming: nominal);
        if (!trace.ReachedMarkedState || !trace.ReachedTargetState || validation is { IsValid: false } ||
            trace.Makespan != schedule.Makespan || !trace.Steps.Select(s => s.Event).SequenceEqual(word))
            throw new InvalidOperationException($"{name} failed timed replay or production-order validation.");
        var metrics = ScheduleMetricsCalculator.Compute(name, trace, validation, elapsed);
        return new(name, word, trace.Makespan, trace.TotalEnergy, elapsed, _nodes, metrics, validation, trace, metadata);
    }

    private sealed class ReplayPath : ISchedulingProblem
    {
        private sealed class Visit(int index, object state) : ExpandedState(index.ToString(),
            state is ModularState m ? m.ActiveTasks : ((AbstractState)state).ActiveTasks(),
            state is ModularState local ? local.IsMarked ? Marking.Marked : Marking.Unmarked : ((AbstractState)state).Marking)
        {
            public override string ToString() => state.ToString()!;
        }

        public AbstractState InitialState { get; }
        public AbstractState TargetState { get; }
        public Scheduler InitialScheduler { get; }
        public Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>> Transitions { get; } = new();
        public DeterministicFiniteAutomaton Supervisor => throw new NotSupportedException();
        public IEnumerable<AbstractEvent> Events => InitialScheduler.ActiveClocks.Keys;
        public int Depth => Transitions.Count;
        public Restriction InitialRestrition(int products) => throw new NotSupportedException();

        internal ReplayPath(LsgeEvaluator evaluator, AbstractEvent[] word)
        {
            InitialScheduler = evaluator._clock;
            var state = evaluator._initial;
            AbstractState visit = InitialState = new Visit(0, state);
            foreach (var e in word)
            {
                state = evaluator.Row(state).Single(edge => edge.Event == e).Next;
                var next = new Visit(Transitions.Count + 1, state);
                Transitions[visit] = new() { [e] = next };
                visit = next;
            }
            TargetState = visit;
        }
    }
}
