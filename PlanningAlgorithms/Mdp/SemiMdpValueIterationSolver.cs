using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Mdp;

/// <summary>Solution of Continuous-Time Semi-MDP (SMDP) Value Iteration over an SCT supervisor.</summary>
public sealed class SemiMdpSolution
{
    internal SemiMdpSolution(
        SctMdpModel model,
        double beta,
        double controllableDiscount,
        double[] values,
        double[] waitValues,
        double[] exitRates,
        double[] uncontrollableRates,
        int iterations,
        double residual)
    {
        Model = model;
        Beta = beta;
        ControllableDiscount = controllableDiscount;
        Values = values;
        WaitValues = waitValues;
        ExitRates = exitRates;
        UncontrollableRates = uncontrollableRates;
        Iterations = iterations;
        Residual = residual;
    }

    /// <summary>Solved logical supervisor model.</summary>
    public SctMdpModel Model { get; }

    /// <summary>Continuous-time discount rate <c>beta &gt; 0</c> (in <c>time^-1</c>).</summary>
    public double Beta { get; }

    /// <summary>Instantaneous controllable action discount factor <c>gamma_c in (0, 1)</c>.</summary>
    public double ControllableDiscount { get; }

    /// <summary>Optimal state values <c>V*(x)</c>.</summary>
    public double[] Values { get; }

    /// <summary>Value <c>Q_wait*(x)</c> of waiting for an uncontrollable event, or NaN when none is enabled.</summary>
    public double[] WaitValues { get; }

    /// <summary>Total exit rate <c>Lambda(x) = sum_{e in Gamma_u(x)} lambda_e</c> for every state.</summary>
    public double[] ExitRates { get; }

    /// <summary>Hazard rates <c>lambda_e = 1 / d_e</c> used for uncontrollable events.</summary>
    public double[] UncontrollableRates { get; }

    /// <summary>Number of Gauss-Seidel Bellman sweeps performed.</summary>
    public int Iterations { get; }

    /// <summary>Final Bellman residual (infinity norm).</summary>
    public double Residual { get; }

    /// <summary>Expected sojourn time <c>tau(x) = 1 / Lambda(x)</c> when waiting in <paramref name="state"/>.</summary>
    public double ExpectedSojournTime(int state) =>
        ExitRates[state] > 0 ? 1.0 / ExitRates[state] : double.PositiveInfinity;

    /// <summary>Action value <c>Q*(x, a) = gamma_c * V*(delta(x, a))</c> of a controllable event, or null when disabled.</summary>
    public double? ControllableValue(int state, int eventId)
    {
        int next = Model.ControllableSuccessor(state, eventId);
        return next < 0 ? null : ControllableDiscount * Values[next];
    }

    /// <summary>Action value <c>Q_wait*(x)</c> of waiting for an enabled uncontrollable event, or null when none is enabled.</summary>
    public double? UncontrollableValue(int state) => double.IsNaN(WaitValues[state]) ? null : WaitValues[state];

    /// <summary>Enabled events ordered by decreasing SMDP action value, ties broken by ordinal event name.</summary>
    public (int EventId, double Value)[] RankedActions(int state)
    {
        var list = new List<(int, double)>();
        var events = Model.ControllableEvents[state];
        var next = Model.ControllableNext[state];
        for (int i = 0; i < events.Length; i++)
            list.Add((events[i], ControllableDiscount * Values[next[i]]));

        if (!double.IsNaN(WaitValues[state]))
        {
            var uEvents = Model.UncontrollableEvents[state];
            for (int i = 0; i < uEvents.Length; i++)
                list.Add((uEvents[i], WaitValues[state]));
        }

        return list
            .OrderByDescending(p => p.Item2)
            .ThenBy(p => Model.Events[p.Item1].ToString(), StringComparer.Ordinal)
            .ToArray();
    }
}

/// <summary>
/// Continuous-Time Semi-MDP (SMDP) Value Iteration solver over an SCT supervisor (Puterman 1994, Ch. 11.5).
/// </summary>
/// <remarks>
/// <para>Active tasks in state <c>x</c> earn continuous reward rate <c>r(x) = model.Rewards[x]</c>.
/// Enabled uncontrollable events <c>e in Gamma_u(x)</c> compete with exponential hazard rates
/// <c>lambda_e = 1 / d_e &gt; 0</c>, total exit rate <c>Lambda(x) = sum_{e in Gamma_u(x)} lambda_e</c>,
/// and expected sojourn time <c>tau(x) = 1 / Lambda(x)</c>.</para>
/// <para>Under continuous-time discount rate <c>beta &gt; 0</c>, waiting yields:
/// <c>Q_wait(x) = (r(x) + sum_{e in Gamma_u(x)} lambda_e V(delta(x, e))) / (beta + Lambda(x))</c>.
/// Instantaneous controllable actions yield <c>Q(x, a) = gamma_c * V(delta(x, a))</c> with
/// <c>gamma_c in (0, 1)</c> close to 1, guaranteeing strict Bellman contraction even with zero-time
/// controllable cycles.</para>
/// </remarks>
public static class SemiMdpValueIterationSolver
{
    /// <summary>Default discount factor for instantaneous controllable transitions.</summary>
    public const double DefaultControllableDiscount = 0.9999;

    /// <summary>Lower bound used to clamp tiny/zero durations when converting to hazard rates.</summary>
    public const double MinDuration = 1e-6;

    /// <summary>
    /// Extracts nominal per-event durations from <see cref="ISchedulingProblem.InitialScheduler"/> for every event in
    /// <paramref name="events"/>. Uncontrollable events with multiple start rules use their arithmetic mean duration;
    /// events without positive timing entries fall back to the mean nominal uncontrollable duration (or 1.0).
    /// </summary>
    public static double[] ExtractNominalDurations(ISchedulingProblem problem, IReadOnlyList<AbstractEvent> events)
    {
        ArgumentNullException.ThrowIfNull(problem);
        return ExtractNominalDurations(problem.InitialScheduler, events);
    }

    /// <summary>Extracts nominal per-event durations from a <see cref="Scheduler"/>'s time table.</summary>
    public static double[] ExtractNominalDurations(Scheduler initialScheduler, IReadOnlyList<AbstractEvent> events)
    {
        ArgumentNullException.ThrowIfNull(initialScheduler);
        ArgumentNullException.ThrowIfNull(events);

        var sums = new Dictionary<AbstractEvent, double>();
        var counts = new Dictionary<AbstractEvent, int>();
        foreach (var (_, rules) in initialScheduler.TimeTable)
        {
            foreach (var (end, dt) in rules)
            {
                if (!float.IsFinite(dt) || dt <= 0f) continue;
                sums[end] = sums.GetValueOrDefault(end) + dt;
                counts[end] = counts.GetValueOrDefault(end) + 1;
            }
        }

        double totalKnown = 0;
        int knownCount = 0;
        var durations = new double[events.Count];
        for (int i = 0; i < events.Count; i++)
        {
            var ev = events[i];
            if (!ev.IsControllable && counts.TryGetValue(ev, out int c) && c > 0)
            {
                double mean = Math.Max(MinDuration, sums[ev] / c);
                durations[i] = mean;
                totalKnown += mean;
                knownCount++;
            }
        }

        double fallback = knownCount > 0 ? totalKnown / knownCount : 1.0;
        for (int i = 0; i < events.Count; i++)
        {
            if (!events[i].IsControllable && durations[i] <= 0)
                durations[i] = fallback;
        }
        return durations;
    }

    /// <summary>Converts per-event durations <c>d_e</c> into hazard rates <c>lambda_e = 1 / d_e</c> for uncontrollable events.</summary>
    public static double[] RatesFromDurations(double[] durations, bool[] isUncontrollable)
    {
        ArgumentNullException.ThrowIfNull(durations);
        ArgumentNullException.ThrowIfNull(isUncontrollable);
        if (durations.Length != isUncontrollable.Length)
            throw new ArgumentException("Durations and uncontrollability flags must have the same length.");

        var rates = new double[durations.Length];
        for (int i = 0; i < durations.Length; i++)
        {
            if (!isUncontrollable[i]) continue;
            double d = durations[i];
            if (!double.IsFinite(d) || d <= 0)
                throw new ArgumentOutOfRangeException(nameof(durations), $"Duration at index {i} must be finite and positive.");
            rates[i] = 1.0 / Math.Max(MinDuration, d);
        }
        return rates;
    }

    /// <summary>
    /// Computes the scale-free continuous-time discount rate <c>beta = (1 - gamma) / (gamma * d_bar)</c>,
    /// where <c>d_bar</c> is the mean nominal uncontrollable duration. When all durations equal <c>d_bar</c>
    /// and <c>|Gamma_u(x)| = 1</c>, the effective per-event discount <c>Lambda(x) / (beta + Lambda(x))</c>
    /// equals <c>gamma</c> identically.
    /// </summary>
    public static double CalibrateBeta(
        double[] nominalDurations,
        bool[] isUncontrollable,
        double gamma = ModifiedValueIterationSolver.DefaultGamma)
    {
        ArgumentNullException.ThrowIfNull(nominalDurations);
        ArgumentNullException.ThrowIfNull(isUncontrollable);
        if (nominalDurations.Length != isUncontrollable.Length)
            throw new ArgumentException("Durations and uncontrollability flags must have the same length.");
        if (!(gamma > 0 && gamma < 1))
            throw new ArgumentOutOfRangeException(nameof(gamma), "Gamma must lie in (0, 1).");

        double sum = 0;
        int count = 0;
        for (int i = 0; i < nominalDurations.Length; i++)
        {
            if (!isUncontrollable[i]) continue;
            double d = nominalDurations[i];
            if (double.IsFinite(d) && d > 0)
            {
                sum += Math.Max(MinDuration, d);
                count++;
            }
        }

        double meanDuration = count > 0 ? sum / count : 1.0;
        return (1.0 - gamma) / (gamma * meanDuration);
    }

    /// <summary>Solves the continuous-time SMDP Bellman equations via Gauss-Seidel value iteration.</summary>
    public static SemiMdpSolution Solve(
        SctMdpModel model,
        double[] uncontrollableRates,
        double beta,
        double controllableDiscount = DefaultControllableDiscount,
        double tolerance = 1e-12,
        int maxIterations = 1_000_000,
        double[]? initialValues = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(uncontrollableRates);
        if (uncontrollableRates.Length != model.Events.Length)
            throw new ArgumentException(
                $"Expected {model.Events.Length} event rates, got {uncontrollableRates.Length}.",
                nameof(uncontrollableRates));
        if (!double.IsFinite(beta) || beta <= 0)
            throw new ArgumentOutOfRangeException(nameof(beta), "Beta must be finite and strictly positive.");
        if (!double.IsFinite(controllableDiscount) || controllableDiscount <= 0 || controllableDiscount >= 1)
            throw new ArgumentOutOfRangeException(nameof(controllableDiscount), "Controllable discount must lie in (0, 1).");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tolerance);

        var ratesCopy = new double[uncontrollableRates.Length];
        for (int e = 0; e < uncontrollableRates.Length; e++)
        {
            double r = uncontrollableRates[e];
            if (model.Uncontrollable[e] && (!double.IsFinite(r) || r <= 0))
                throw new ArgumentOutOfRangeException(nameof(uncontrollableRates),
                    $"Hazard rate for uncontrollable event {model.Events[e]} must be finite and positive.");
            ratesCopy[e] = model.Uncontrollable[e] ? r : 0.0;
        }

        int n = model.StateCount;
        var v = new double[n];
        if (initialValues is not null)
        {
            if (initialValues.Length != n)
                throw new ArgumentException(
                    $"Expected {n} initial values, got {initialValues.Length}.",
                    nameof(initialValues));
            Array.Copy(initialValues, v, n);
        }

        // Precompute total exit rate Lambda(x) and denominator 1 / (beta + Lambda(x)) for every state.
        var exitRates = new double[n];
        var invDenom = new double[n];
        for (int x = 0; x < n; x++)
        {
            var uEvents = model.UncontrollableEvents[x];
            double lambdaSum = 0;
            for (int i = 0; i < uEvents.Length; i++)
                lambdaSum += ratesCopy[uEvents[i]];
            exitRates[x] = lambdaSum;
            invDenom[x] = uEvents.Length > 0 ? 1.0 / (beta + lambdaSum) : 0.0;
        }

        double residual = double.PositiveInfinity;
        int iterations = 0;
        while (residual > tolerance && iterations < maxIterations)
        {
            residual = Sweep(model, ratesCopy, invDenom, beta, controllableDiscount, v);
            iterations++;
        }

        var wait = new double[n];
        for (int x = 0; x < n; x++)
            wait[x] = WaitValue(model, ratesCopy, invDenom[x], v, x);

        return new SemiMdpSolution(model, beta, controllableDiscount, v, wait, exitRates, ratesCopy, iterations, residual);
    }

    private static double Sweep(
        SctMdpModel model,
        double[] rates,
        double[] invDenom,
        double beta,
        double gammaC,
        double[] v)
    {
        double residual = 0;
        for (int x = 0; x < model.StateCount; x++)
        {
            double best = double.NegativeInfinity;
            var succ = model.ControllableNext[x];
            for (int i = 0; i < succ.Length; i++)
            {
                double q = gammaC * v[succ[i]];
                if (q > best) best = q;
            }

            double w = WaitValue(model, rates, invDenom[x], v, x);
            if (!double.IsNaN(w) && w > best) best = w;
            if (double.IsNegativeInfinity(best)) best = model.Rewards[x] / beta;

            double diff = Math.Abs(best - v[x]);
            if (diff > residual) residual = diff;
            // Gauss-Seidel update in-place.
            v[x] = best;
        }
        return residual;
    }

    private static double WaitValue(SctMdpModel model, double[] rates, double invDenom, double[] v, int x)
    {
        var uNext = model.UncontrollableNext[x];
        if (uNext.Length == 0) return double.NaN;
        var uEvents = model.UncontrollableEvents[x];
        double num = model.Rewards[x];
        for (int i = 0; i < uNext.Length; i++)
            num += rates[uEvents[i]] * v[uNext[i]];
        return num * invDenom;
    }
}
