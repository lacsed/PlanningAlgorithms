using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Value key for a supervisor state, remaining order and relative clocks within one environment.</summary>
/// <remarks>Slots follow fixed event orders. Absolute elapsed time does not affect future rewards.</remarks>
public readonly record struct MdpStateKey
{
    private readonly object _state;
    private readonly uint[] _slots;
    private readonly int _hash;

    internal MdpStateKey(object state, Restriction remaining, Scheduler scheduler,
        AbstractEvent[] starts, AbstractEvent[] clocks)
    {
        _state = state;
        _slots = new uint[starts.Length + clocks.Length];
        int index = 0;
        foreach (var e in starts) _slots[index++] = remaining[e];
        foreach (var e in clocks) _slots[index++] = BitConverter.SingleToUInt32Bits(scheduler[e]);
        var hash = new HashCode();
        hash.Add(state);
        foreach (var slot in _slots) hash.Add(slot);
        _hash = hash.ToHashCode();
    }

    /// <inheritdoc/>
    public bool Equals(MdpStateKey other) => _hash == other._hash && Equals(_state, other._state)
        && _slots.AsSpan().SequenceEqual(other._slots);

    /// <inheritdoc/>
    public override int GetHashCode() => _hash;

    /// <summary>Stable lookup key for a trained policy on the same supervisor and batch layout.</summary>
    public override string ToString() => _slots is null ? string.Empty : $"{_state}:{string.Join(',', _slots)}";
}

/// <summary>One firing, including its immediate reward and the terminal status of its successor.</summary>
public readonly record struct MdpStepResult(MdpStateKey NextStateKey, double Reward, bool IsTerminal,
    bool ReachedGoal, bool IsDeadlock, float DeltaTime, double StepEnergy);

/// <summary>Maps admissible timed supervisor firings to decisions for a fixed production order.</summary>
/// <remarks>Training uses nominal durations. Duration overrides are applied during result replay.</remarks>
public sealed class SctMdpEnvironment
{
    private readonly Dictionary<AbstractState, Dictionary<AbstractEvent, AbstractState>>? _transitions;
    private readonly IModularSchedulingProblem? _modular;
    private readonly object _initial, _target;
    private readonly Scheduler _initialScheduler;
    private readonly AbstractEvent[] _starts, _clocks;
    private readonly MdpConfig _config;
    private readonly bool _controllableFirst;
    private readonly EnergyProfile? _energy;
    private readonly ResourceMap? _resources;
    private ImmutableDictionary<(AbstractEvent Start, string Resource), int> _busy = ImmutableDictionary<(AbstractEvent, string), int>.Empty;
    private object _state;
    private Restriction _remaining;
    private Scheduler _scheduler;

    /// <summary>Creates an environment on the global supervisor's transition table.</summary>
    public SctMdpEnvironment(ISchedulingProblem problem, PlanningOptions? options = null, MdpConfig? config = null)
        : this(problem ?? throw new ArgumentNullException(nameof(problem)), null, options ?? new(), config ?? new()) { }

    /// <summary>Creates a local environment without querying any global supervisor properties.</summary>
    public static SctMdpEnvironment ForModular(IModularSchedulingProblem problem, PlanningOptions? options = null,
        MdpConfig? config = null) =>
        new(null, problem ?? throw new ArgumentNullException(nameof(problem)), options ?? new(), config ?? new());

    private SctMdpEnvironment(ISchedulingProblem? global, IModularSchedulingProblem? modular,
        PlanningOptions options, MdpConfig config)
    {
        _config = config;
        _controllableFirst = options.ControllableFirst;
        _modular = modular;
        if (modular is not null)
        {
            if (options.ProductBatch is { } batch)
            {
                if (modular is not IMultiProductProblem multi)
                    throw new ArgumentException("Named batches require an IMultiProductProblem.", nameof(options));
                InitialRestriction = multi.InitialRestriction(batch);
                Depth = multi.ComputeDepth(batch);
            }
            else
            {
                ArgumentOutOfRangeException.ThrowIfNegative(options.Products);
                InitialRestriction = modular.InitialModularRestriction(options.Products);
                Depth = checked(modular.Depth * options.Products);
            }
            _initial = modular.InitialModularState;
            _target = modular.TargetModularState;
            _initialScheduler = modular.InitialScheduler;
        }
        else
        {
            ArgumentNullException.ThrowIfNull(global);
            (InitialRestriction, Depth) = PlanningHelper.ResolveBatch(global, options);
            _initial = global.InitialState;
            _target = global.TargetState;
            _initialScheduler = global.InitialScheduler;
            _transitions = global.Transitions;
        }

        object problem = (object?)modular ?? global!;
        _energy = options.EnergyProfile ?? (problem as IEnergyAwareProblem)?.EnergyProfile;
        var timers = _initialScheduler.TimeTable;
        _starts = InitialRestriction.Counts.Keys.Where(e => e.IsControllable)
            .OrderBy(e => e.ToString(), StringComparer.Ordinal).ToArray();
        // A controllable with a constant zero clock needs no slot, but timed starts do.
        _clocks = _initialScheduler.ActiveClocks.Where(p => !p.Key.IsControllable || p.Value != 0)
            .Select(p => p.Key).Union(timers.Values.SelectMany(row => row.Select(t => t.end)))
            .OrderBy(e => e.ToString(), StringComparer.Ordinal).ToArray();
        if (_energy is not null)
        {
            var map = (problem as IResourceMappedProblem)?.ResourceMap;
            var operations = map?.Operations.ToList() ?? [];
            // Match the replay simulator's synthetic resources for unmapped timers.
            foreach (var (start, ends) in timers)
                foreach (var (end, dt) in ends)
                    if (map is null || !map.ByStartEvent[start].Any(op => op.EndEvent == end))
                        operations.Add(new ResourceOperation($"E_{start}", $"{start} → {end}", start, end, dt));
            _resources = new ResourceMap(operations);
        }
        _state = _initial;
        _remaining = InitialRestriction;
        _scheduler = _initialScheduler;
        Refresh();
    }

    /// <summary>Gets the requested batch before any firings.</summary>
    public Restriction InitialRestriction { get; }

    /// <summary>Gets the event horizon of the requested order.</summary>
    public int Depth { get; }

    /// <summary>Gets the key for the current decision.</summary>
    public MdpStateKey CurrentStateKey { get; private set; }

    /// <summary>Gets the currently admissible actions after timing and production checks.</summary>
    public IReadOnlyList<AbstractEvent> EnabledActions { get; private set; } = [];

    /// <summary>Gets whether the marked target and the production goal have both been reached.</summary>
    public bool ReachedGoal { get; private set; }

    /// <summary>Gets whether the episode has ended, successfully or otherwise.</summary>
    public bool IsTerminal => EnabledActions.Count == 0;

    /// <summary>Gets whether no action can fire before the production goal is met.</summary>
    public bool IsDeadlock => IsTerminal && !ReachedGoal;

    /// <summary>Gets the current nominal schedule time.</summary>
    public float ElapsedTime => _scheduler.ElapsedTime;

    /// <summary>Restores the original order, supervisor state, resources and event clocks.</summary>
    public MdpStateKey Reset()
    {
        _state = _initial;
        _remaining = InitialRestriction;
        _scheduler = _initialScheduler;
        _busy = _busy.Clear();
        Refresh();
        return CurrentStateKey;
    }

    // All mutable episode data are replaced, not mutated, when advancing a branch.
    internal SctMdpEnvironment Fork() => (SctMdpEnvironment)MemberwiseClone();

    /// <summary>Fires an enabled event and charges the preceding wait, firing cost and any terminal reward.</summary>
    /// <exception cref="InvalidOperationException">The action is disabled or has no successor.</exception>
    public MdpStepResult Step(AbstractEvent action)
    {
        if (!EnabledActions.Contains(action))
            throw new InvalidOperationException($"Event {action} is not enabled.");

        object next;
        if (_modular is not null)
        {
            if (!_modular.TryTransition((ModularState)_state, action, out var successor) || successor is null)
                throw new InvalidOperationException($"No synchronized transition for {action}.");
            next = successor;
        }
        else next = _transitions![(AbstractState)_state][action];

        var nextScheduler = _scheduler.Update(action);
        float dt = nextScheduler.ElapsedTime - _scheduler.ElapsedTime;
        double energy = 0;
        if (_energy is not null)
        {
            uint tasks = _state is ModularState local ? local.ActiveTasks : ((AbstractState)_state).ActiveTasks();
            energy = _energy.ComputeStepEnergy(action, dt, checked((int)tasks),
                _busy.Keys.Select(key => key.Resource).Distinct());
            UpdateResources(action);
        }
        _state = next;
        if (action.IsControllable) _remaining = _remaining.Update(action);
        _scheduler = nextScheduler;
        Refresh();

        double reward = -dt - _config.EnergyWeight * energy;
        if (ReachedGoal) reward += _config.GoalBonus;
        else if (IsDeadlock) reward -= _config.DeadlockPenalty;
        return new(CurrentStateKey, reward, IsTerminal, ReachedGoal, IsDeadlock, dt, energy);
    }

    private void UpdateResources(AbstractEvent action)
    {
        // Alternative finishes for a single start engage the resource only once.
        foreach (var key in _resources!.ByEndEvent[action].Select(op => (op.StartEvent, op.ResourceName)).Distinct())
        {
            if (!_busy.TryGetValue(key, out var count)) continue;
            _busy = count == 1 ? _busy.Remove(key) : _busy.SetItem(key, count - 1);
        }
        foreach (var resource in _resources.ByStartEvent[action].Select(op => op.ResourceName).Distinct())
        {
            var key = (action, resource);
            _busy = _busy.SetItem(key, _busy.GetValueOrDefault(key) + 1);
        }
    }

    private void Refresh()
    {
        CurrentStateKey = new(_state, _remaining, _scheduler, _starts, _clocks);
        ReachedGoal = _remaining.IsEmpty && _state.Equals(_target) &&
            (_state is ModularState local ? local.IsMarked : ((AbstractState)_state).IsMarked);
        if (ReachedGoal)
        {
            EnabledActions = [];
            return;
        }

        var actions = _scheduler.Enabled;
        if (_modular is not null) actions.IntersectWith(_modular.GetEnabledEvents((ModularState)_state));
        else if (_transitions!.TryGetValue((AbstractState)_state, out var outgoing)) actions.IntersectWith(outgoing.Keys);
        else actions.Clear();
        var enabled = actions.Where(e => !e.IsControllable || _remaining.CanFire(e)).ToList();
        if (_controllableFirst && enabled.Any(e => e.IsControllable))
            enabled.RemoveAll(e => !e.IsControllable);
        enabled.Sort((a, b) => string.CompareOrdinal(a.ToString(), b.ToString()));
        EnabledActions = enabled.AsReadOnly();
    }
}
